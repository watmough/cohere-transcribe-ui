//! The model, loaded once and shared by every connection: one inference at a time.
const std = @import("std");
const cohere = @import("cohere");

pub const sample_rate = 16000;
pub const languages = [_][]const u8{ "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh" };
pub const Mode = cohere.TranscriptMode;

pub const Word = struct {
    text: []u8,
    /// Seconds from the start of the transcribed audio, rounded to 10 ms as the processor reports them.
    start: f64,
    end: f64,
};

pub const Transcript = struct {
    text: []u8,
    /// Only with timestamps; empty otherwise.
    words: []Word = &.{},
    elapsed: f64,

    pub fn deinit(t: Transcript, gpa: std.mem.Allocator) void {
        gpa.free(t.text);
        freeWords(gpa, t.words);
    }
};

pub fn freeWords(gpa: std.mem.Allocator, words: []Word) void {
    for (words) |w| gpa.free(w.text);
    gpa.free(words);
}

pub const Engine = struct {
    io: std.Io,
    model: *cohere.Model,
    mutex: std.Io.Mutex = .init,
    device: []const u8,
    /// Whether the checkpoint has the word-timestamp heads and alignment tokenizer
    /// (set by `probeTimestamps`).
    timestamps: bool = false,

    pub fn load(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Engine {
        const model = try cohere.Model.load(gpa, dir);
        return .{ .io = io, .model = model, .device = model.ctx.deviceName() };
    }

    /// Warm up, and find out whether the checkpoint can time words: checkpoints converted
    /// before word timestamps transcribe but fail a timestamped run.
    pub fn probeTimestamps(e: *Engine, gpa: std.mem.Allocator) !void {
        const zeros = try gpa.alloc(f32, sample_rate);
        defer gpa.free(zeros);
        @memset(zeros, 0);
        (try e.run(gpa, zeros, .en, .verbatim, false)).deinit(gpa);
        e.timestamps = true;
        const r = e.run(gpa, zeros, .en, .verbatim, true) catch |err| switch (err) {
            error.CheckpointLacksAlignmentHeads, error.CheckpointLacksAlignmentTokenizer => {
                e.timestamps = false;
                return;
            },
            else => |x| return x,
        };
        r.deinit(gpa);
    }

    /// `language` null means automatic language identification. Words are only
    /// timed when `timestamps` is set and the checkpoint supports it.
    pub fn transcribe(e: *Engine, gpa: std.mem.Allocator, pcm: []const f32, language: ?[]const u8, mode: Mode, timestamps: bool) !Transcript {
        const lang: cohere.Language = if (language) |l| cohere.Language.fromCode(l) orelse return error.UnsupportedLanguage else .auto;
        return e.run(gpa, pcm, lang, mode, timestamps and e.timestamps);
    }

    fn run(e: *Engine, gpa: std.mem.Allocator, pcm: []const f32, lang: cohere.Language, mode: Mode, timestamps: bool) !Transcript {
        e.mutex.lockUncancelable(e.io);
        defer e.mutex.unlock(e.io);
        const start = cohere.io.now() catch 0;
        const result = try e.model.transcribe(gpa, pcm, .{ .language = lang, .mode = mode, .timestamps = timestamps });
        const elapsed = (cohere.io.now() catch start) - start;
        defer {
            gpa.free(result.tokens);
            for (result.words) |w| gpa.free(w.text);
            gpa.free(result.words);
            if (result.alignment_error) |msg| gpa.free(msg);
        }
        if (result.alignment_error) |msg| std.debug.print("word timestamps: {s}\n", .{msg});
        errdefer gpa.free(result.text);
        const words = try gpa.alloc(Word, result.words.len);
        // Take over the word texts (so the deferred free above must not free them)
        for (result.words, words) |*w, *o| {
            o.* = .{ .text = w.text, .start = centi(w.start), .end = centi(w.end) };
            w.text = &.{};
        }
        return .{ .text = result.text, .words = words, .elapsed = @max(0, elapsed) };
    }
};

/// Seconds rounded to 10 ms, as `nano transcribe --timestamps --json` reports them.
fn centi(seconds: f64) f64 {
    return @round(seconds * 100) / 100;
}

pub fn isLanguage(code: []const u8) bool {
    for (languages) |l| if (std.mem.eql(u8, l, code)) return true;
    return false;
}
