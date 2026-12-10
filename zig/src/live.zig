//! Live transcription: a port of LiveSession in server.py.
//!
//! The model is not a streaming model, but it is fast enough to fake it: the
//! browser streams 16 kHz float32 PCM over a WebSocket, a simple energy-based
//! voice activity detector splits it into utterances, and the in-progress
//! utterance is re-transcribed every ~0.3 s ("partial"). When the speaker
//! pauses the utterance is transcribed once more, with word timestamps when the
//! checkpoint has them, and committed ("final"). Utterances that run past
//! MAX_SEGMENT are committed up to a word boundary a couple of seconds before
//! the end, or, for checkpoints without word timestamps, up to the quietest
//! moment there.
const std = @import("std");
const engine_mod = @import("engine.zig");
const text = @import("text.zig");
const Engine = engine_mod.Engine;

pub const sample_rate = engine_mod.sample_rate;
const FRAME = 480; // 30 ms VAD frames
const PREROLL_FRAMES = 17; // keep ~500 ms of audio before speech starts
const END_SILENCE = 1.0; // seconds of silence that ends an utterance
const MIN_SPEECH = 0.25; // utterances with less speech than this are dropped
const PARTIAL_EVERY = 0.3; // seconds of new audio between partial updates
const MAX_SEGMENT = 20.0; // force a commit when an utterance gets this long
const COMMIT_HOLDBACK = 2.0; // on a forced commit, leave the last N seconds uncommitted
const RECENT = 100;

pub const Event = struct {
    kind: enum { partial, final },
    text: []u8,
    /// Finals only: timed words on the whole stream's timeline (empty without timestamps).
    words: []engine_mod.Word = &.{},
    elapsed: ?f64 = null,
};

pub const Session = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    engine: *Engine,
    language: ?[]const u8,
    mode: engine_mod.Mode,

    // Shared with the receiving thread
    mutex: std.Io.Mutex = .init,
    pending: std.ArrayList(f32) = .empty,
    stop_requested: bool = false,

    carry: std.ArrayList(f32) = .empty,
    total: u64 = 0, // samples seen, absolute timeline
    preroll: std.ArrayList(f32) = .empty, // up to PREROLL_FRAMES frames
    recent_rms: [RECENT]f64 = undefined,
    recent_len: usize = 0,
    recent_pos: usize = 0,
    in_seg: bool = false,
    seg: std.ArrayList(f32) = .empty, // the current utterance
    seg_chunks: usize = 0, // len(self.seg) in server.py: frames, counting a short one as whole
    seg_start: i64 = 0, // absolute sample index where it starts
    silence: usize = 0, // consecutive silent frames in the utterance
    speech: usize = 0, // speech frames in the utterance
    last_partial: usize = 0, // utterance length at the last partial
    continuing: bool = false, // utterance continues a sentence cut by a forced commit
    finished: bool = false,

    pub fn deinit(s: *Session) void {
        s.pending.deinit(s.gpa);
        s.carry.deinit(s.gpa);
        s.preroll.deinit(s.gpa);
        s.seg.deinit(s.gpa);
    }

    /// Called from the receiving thread.
    pub fn feed(s: *Session, bytes: []const u8) !void {
        const n = bytes.len / 4;
        s.mutex.lockUncancelable(s.io);
        defer s.mutex.unlock(s.io);
        const dst = try s.pending.addManyAsSlice(s.gpa, n);
        for (dst, 0..) |*d, i| d.* = @bitCast(std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little));
    }

    /// Called from the receiving thread.
    pub fn stop(s: *Session) void {
        s.mutex.lockUncancelable(s.io);
        defer s.mutex.unlock(s.io);
        s.stop_requested = true;
    }

    fn fix(s: *Session, t: []const u8) ![]u8 {
        return if (s.continuing) text.decapitalize(s.gpa, t) else s.gpa.dupe(u8, t);
    }

    fn isSpeech(s: *Session, frame: []const f32) bool {
        var sum: f64 = 0;
        for (frame) |x| sum += @as(f64, x) * x;
        const rms = @sqrt(sum / @as(f64, @floatFromInt(frame.len)));
        s.recent_rms[s.recent_pos] = rms;
        s.recent_pos = (s.recent_pos + 1) % RECENT;
        s.recent_len = @min(s.recent_len + 1, RECENT);
        // np.percentile(recent, 10), linear interpolation
        var sorted: [RECENT]f64 = undefined;
        const v = sorted[0..s.recent_len];
        @memcpy(v, s.recent_rms[0..s.recent_len]);
        std.mem.sort(f64, v, {}, std.sort.asc(f64));
        const pos = 0.1 * @as(f64, @floatFromInt(v.len - 1));
        const lo: usize = @intFromFloat(@floor(pos));
        const hi = @min(lo + 1, v.len - 1);
        const noise = v[lo] + (v[hi] - v[lo]) * (pos - @floor(pos));
        return rms > @max(0.006, noise * 3);
    }

    fn run(s: *Session, audio: []const f32, timestamps: bool) !engine_mod.Transcript {
        return s.engine.transcribe(s.gpa, audio, s.language, s.mode, timestamps);
    }

    /// Copies of `words` moved onto the whole stream's timeline (rounded to 1 ms), the
    /// first passed through the decapitalize fix.
    fn offsetWords(s: *Session, words: []const engine_mod.Word) ![]engine_mod.Word {
        const offset = @as(f64, @floatFromInt(s.seg_start)) / sample_rate;
        const out = try s.gpa.alloc(engine_mod.Word, words.len);
        var done: usize = 0;
        errdefer {
            for (out[0..done]) |w| s.gpa.free(w.text);
            s.gpa.free(out);
        }
        for (words, out, 0..) |w, *o, i| {
            o.* = .{
                .text = if (i == 0) try s.fix(w.text) else try s.gpa.dupe(u8, w.text),
                .start = milli(w.start + offset),
                .end = milli(w.end + offset),
            };
            done += 1;
        }
        return out;
    }

    /// Transcribe a whole utterance with timestamps and emit it as final.
    fn commit(s: *Session, events: *std.ArrayList(Event)) !void {
        if (@as(f64, @floatFromInt(s.speech * FRAME)) < MIN_SPEECH * sample_rate) return;
        const r = try s.run(s.seg.items, true);
        defer r.deinit(s.gpa);
        const t = text.strip(r.text);
        if (t.len == 0) return;
        const words = try s.offsetWords(r.words);
        errdefer engine_mod.freeWords(s.gpa, words);
        const fixed = try s.fix(t);
        errdefer s.gpa.free(fixed);
        try events.append(s.gpa, .{ .kind = .final, .text = fixed, .words = words, .elapsed = r.elapsed });
    }

    fn endUtterance(s: *Session, events: *std.ArrayList(Event)) !void {
        // Trailing silence is kept: quiet words can be misread as silence by the VAD
        try s.commit(events);
        s.in_seg = false;
        s.seg.clearRetainingCapacity();
        s.seg_chunks = 0;
        s.speech = 0;
        s.silence = 0;
        s.last_partial = 0;
        s.continuing = false;
        try events.append(s.gpa, .{ .kind = .partial, .text = try s.gpa.dupe(u8, "") });
    }

    fn forceCommit(s: *Session, events: *std.ArrayList(Event)) !void {
        if (!s.engine.timestamps) return s.forceCommitAtQuietest(events);
        const audio = s.seg.items;
        const r = try s.run(audio, true);
        defer r.deinit(s.gpa);
        const cutoff = @as(f64, @floatFromInt(audio.len)) / sample_rate - COMMIT_HOLDBACK;
        var kept: std.ArrayList(engine_mod.Word) = .empty;
        defer kept.deinit(s.gpa);
        for (r.words) |w| if (w.end <= cutoff) try kept.append(s.gpa, w);
        const keep = kept.items.len;
        var cut: usize = undefined;
        if (keep > 0) {
            cut = @intFromFloat(kept.items[keep - 1].end * sample_rate);
            const words = try s.offsetWords(kept.items);
            errdefer engine_mod.freeWords(s.gpa, words);
            const joined = try text.joinWords(s.gpa, words);
            errdefer s.gpa.free(joined);
            try events.append(s.gpa, .{ .kind = .final, .text = joined, .words = words, .elapsed = r.elapsed });
            s.continuing = !text.endsSentence(joined);
        } else {
            // Nothing recognisable: drop all but the holdback
            cut = audio.len - @as(usize, @intFromFloat(COMMIT_HOLDBACK * sample_rate));
        }
        s.keepAfter(cut);
    }

    /// Without word timestamps: commit up to the quietest 150 ms, 2 to 4 seconds before the end.
    fn forceCommitAtQuietest(s: *Session, events: *std.ArrayList(Event)) !void {
        const audio = s.seg.items;
        const frames = audio.len / FRAME;
        const energy = try s.gpa.alloc(f64, frames);
        defer s.gpa.free(energy);
        for (energy, 0..) |*e, i| {
            var sum: f64 = 0;
            for (audio[i * FRAME ..][0..FRAME]) |x| sum += @as(f64, x) * x;
            e.* = sum / FRAME;
        }
        // np.convolve(energy, np.ones(5), mode="same"): 5 frames centred on each one
        const first = frames - @as(usize, @intFromFloat(@round(2 * COMMIT_HOLDBACK * sample_rate / @as(f64, FRAME))));
        const last = frames - @as(usize, @intFromFloat(@round(COMMIT_HOLDBACK * sample_rate / @as(f64, FRAME))));
        var best: usize = first;
        var best_v: f64 = std.math.inf(f64);
        for (first..last) |i| {
            var w: f64 = 0;
            const lo = if (i >= 2) i - 2 else 0;
            for (lo..@min(i + 3, frames)) |j| w += energy[j];
            if (w < best_v) {
                best_v = w;
                best = i;
            }
        }
        const cut = best * FRAME + FRAME / 2;

        const head = try s.run(audio[0..cut], false);
        defer head.deinit(s.gpa);
        var t: []const u8 = text.strip(head.text);
        var elapsed = head.elapsed;
        var matched: ?[]u8 = null;
        defer if (matched) |m| s.gpa.free(m);
        var whole_text: ?[]u8 = null;
        defer if (whole_text) |w| s.gpa.free(w);
        if (t.len > 0 and !text.hasCjk(t)) {
            // The model ends every clip like a sentence. Take the same words from a transcript
            // of the whole utterance instead, which has the punctuation of the sentence going on.
            const whole = try s.run(audio, false);
            whole_text = whole.text;
            engine_mod.freeWords(s.gpa, whole.words);
            elapsed += whole.elapsed;
            matched = try text.matchingPrefix(s.gpa, whole.text, t);
            if (matched) |m| t = m;
        }
        if (t.len > 0) {
            try events.append(s.gpa, .{ .kind = .final, .text = try s.fix(t), .elapsed = elapsed });
            s.continuing = !text.endsSentence(t);
        }
        s.keepAfter(cut);
    }

    /// Keep the audio after the cut as the start of the next segment.
    fn keepAfter(s: *Session, cut: usize) void {
        const audio = s.seg.items;
        const rest = audio.len - cut;
        std.mem.copyForwards(f32, s.seg.items[0..rest], audio[cut..]);
        s.seg.shrinkRetainingCapacity(rest);
        s.seg_chunks = (rest + FRAME - 1) / FRAME;
        s.seg_start += @intCast(cut);
        s.last_partial = 0;
    }

    /// Process newly received audio. Events own their text (free with `freeEvents`).
    pub fn step(s: *Session, events: *std.ArrayList(Event)) !void {
        var stopping: bool = undefined;
        {
            s.mutex.lockUncancelable(s.io);
            defer s.mutex.unlock(s.io);
            try s.carry.appendSlice(s.gpa, s.pending.items);
            s.pending.clearRetainingCapacity();
            stopping = s.stop_requested;
        }
        const data = s.carry.items;
        const n = data.len / FRAME;
        for (0..n) |i| {
            const frame = data[i * FRAME ..][0..FRAME];
            const speech = s.isSpeech(frame);
            const frame_start: i64 = @intCast(s.total);
            s.total += FRAME;
            if (!s.in_seg) {
                if (speech) {
                    s.in_seg = true;
                    s.seg.clearRetainingCapacity();
                    try s.seg.appendSlice(s.gpa, s.preroll.items);
                    try s.seg.appendSlice(s.gpa, frame);
                    s.seg_chunks = s.preroll.items.len / FRAME + 1;
                    s.seg_start = frame_start - @as(i64, @intCast(s.preroll.items.len));
                    s.preroll.clearRetainingCapacity();
                    s.speech = 1;
                    s.silence = 0;
                } else {
                    if (s.preroll.items.len >= PREROLL_FRAMES * FRAME) {
                        std.mem.copyForwards(f32, s.preroll.items, s.preroll.items[FRAME..]);
                        s.preroll.shrinkRetainingCapacity(s.preroll.items.len - FRAME);
                    }
                    try s.preroll.appendSlice(s.gpa, frame);
                }
                continue;
            }
            try s.seg.appendSlice(s.gpa, frame);
            s.seg_chunks += 1;
            if (speech) {
                s.speech += 1;
                s.silence = 0;
            } else {
                s.silence += 1;
                if (@as(f64, @floatFromInt(s.silence * FRAME)) >= END_SILENCE * sample_rate)
                    try s.endUtterance(events);
            }
        }
        const rest = data.len - n * FRAME;
        std.mem.copyForwards(f32, s.carry.items[0..rest], data[n * FRAME ..]);
        s.carry.shrinkRetainingCapacity(rest);

        if (stopping) {
            if (s.in_seg) try s.endUtterance(events);
            s.finished = true;
            return;
        }

        if (s.in_seg) {
            const seg_len = s.seg_chunks * FRAME;
            if (@as(f64, @floatFromInt(seg_len)) >= MAX_SEGMENT * sample_rate) {
                try s.forceCommit(events);
            } else if (@as(f64, @floatFromInt(seg_len - s.last_partial)) >= PARTIAL_EVERY * sample_rate and
                @as(f64, @floatFromInt(s.speech * FRAME)) >= MIN_SPEECH * sample_rate)
            {
                const r = try s.run(s.seg.items, false);
                defer r.deinit(s.gpa);
                s.last_partial = seg_len;
                try events.append(s.gpa, .{ .kind = .partial, .text = try s.fix(text.strip(r.text)), .elapsed = r.elapsed });
            }
        }
    }

    pub fn audioTime(s: *const Session) f64 {
        return @as(f64, @floatFromInt(s.total)) / sample_rate;
    }
};

pub fn freeEvents(gpa: std.mem.Allocator, events: *std.ArrayList(Event)) void {
    for (events.items) |e| {
        gpa.free(e.text);
        engine_mod.freeWords(gpa, e.words);
    }
    events.clearRetainingCapacity();
}

/// Python's round(x, 3).
fn milli(x: f64) f64 {
    return @round(x * 1000) / 1000;
}
