//! cohere-transcribe-server: the HTTP/WebSocket contract of ../server.py in one
//! Zig binary, with nanoattention's Cohere Transcribe 2.0 Nano engine (Metal)
//! loaded once in-process.
//!
//!   cohere-transcribe-server --checkpoint DIR [--host 127.0.0.1] [--port 8778] [--index PATH]
const std = @import("std");
const Io = std.Io;
const http = std.http;
const engine_mod = @import("engine.zig");
const live = @import("live.zig");
const form = @import("form.zig");
const decode = @import("decode.zig");
const text = @import("text.zig");
const Engine = engine_mod.Engine;

const embedded_index = @embedFile("index.html");
const model_key = "metal";
const model_id = "nanoattention/cohere-transcribe-2.0-nano-q8";
const model_label = "Nano (nanoattention)";
const max_upload = 1 << 30;

const App = struct {
    gpa: std.mem.Allocator,
    io: Io,
    engine: Engine,
    index_path: ?[]const u8,
};

const usage =
    \\usage: cohere-transcribe-server --checkpoint DIR [--host HOST] [--port PORT] [--index PATH]
    \\
    \\  --checkpoint DIR  converted nanoattention checkpoint (cohere-transcribe-2.0-nano-q8)
    \\  --host HOST       address to listen on (default 127.0.0.1)
    \\  --port PORT       port to listen on (default 8778)
    \\  --index PATH      serve this file at / instead of the index.html built into the binary
    \\
;

extern "c" fn signal(sig: c_int, handler: ?*const anyopaque) ?*const anyopaque;

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    var host: []const u8 = "127.0.0.1";
    var port: u16 = 8778;
    var checkpoint: ?[]const u8 = null;
    var index_path: ?[]const u8 = null;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            std.debug.print("{s}", .{usage});
            return;
        }
        const eq = std.mem.indexOfScalar(u8, arg, '=');
        const name = if (eq) |e| arg[0..e] else arg;
        const value = if (eq) |e| arg[e + 1 ..] else blk: {
            i += 1;
            if (i >= args.len) fatal("{s} needs a value\n{s}", .{ arg, usage });
            break :blk args[i];
        };
        if (std.mem.eql(u8, name, "--host")) {
            host = value;
        } else if (std.mem.eql(u8, name, "--port")) {
            port = std.fmt.parseInt(u16, value, 10) catch fatal("bad --port {s}\n", .{value});
        } else if (std.mem.eql(u8, name, "--checkpoint")) {
            checkpoint = value;
        } else if (std.mem.eql(u8, name, "--index")) {
            index_path = value;
        } else fatal("unknown option {s}\n{s}", .{ arg, usage });
    }
    const dir = checkpoint orelse fatal("--checkpoint is required\n{s}", .{usage});

    // A client or ffmpeg going away mid-write must be an error, not a dead server
    _ = signal(13, @ptrFromInt(1)); // SIGPIPE, SIG_IGN

    const app = try init.arena.allocator().create(App);
    app.* = .{
        .gpa = gpa,
        .io = io,
        .engine = Engine.load(gpa, io, dir) catch |err| fatal("could not load {s}: {t}\n", .{ dir, err }),
        .index_path = index_path,
    };
    // Warm up so the first real request isn't slow, and find out whether the checkpoint can time words
    app.engine.probeTimestamps(gpa) catch |err| fatal("warm-up transcription failed: {t}\n", .{err});
    std.debug.print("{s} ready on {s}, word timestamps {s}.\n", .{
        model_label,
        app.engine.device,
        if (app.engine.timestamps) "on" else "off (checkpoint converted without the alignment heads: re-convert it)",
    });

    const address = Io.net.IpAddress.parse(host, port) catch
        Io.net.IpAddress.resolve(io, host, port) catch |err| fatal("bad --host {s}: {t}\n", .{ host, err });
    var server = address.listen(io, .{ .reuse_address = true }) catch |err|
        fatal("could not listen on {s}:{d}: {t}\n", .{ host, port, err });
    defer server.deinit(io);
    std.debug.print("Listening on http://{s}:{d}/\n", .{ host, port });

    while (true) {
        const stream = server.accept(io) catch |err| {
            std.debug.print("accept failed: {t}\n", .{err});
            continue;
        };
        const thread = std.Thread.spawn(.{}, serveConnection, .{ app, stream }) catch |err| {
            std.debug.print("could not start a thread: {t}\n", .{err});
            stream.close(io);
            continue;
        };
        thread.detach();
    }
}

fn fatal(comptime fmt: []const u8, args: anytype) noreturn {
    std.debug.print(fmt, args);
    std.process.exit(2);
}

fn serveConnection(app: *App, stream: Io.net.Stream) void {
    const io = app.io;
    defer stream.close(io);
    // Big enough for a whole WebSocket message from the page (readSmallMessage)
    const recv_buf = app.gpa.alloc(u8, 1 << 20) catch return;
    defer app.gpa.free(recv_buf);
    var send_buf: [64 * 1024]u8 = undefined;
    var reader = stream.reader(io, recv_buf);
    var writer = stream.writer(io, &send_buf);
    var server = http.Server.init(&reader.interface, &writer.interface);
    while (true) {
        var request = server.receiveHead() catch return;
        const upgraded = handle(app, &request, stream) catch |err| {
            std.debug.print("{s}: {t}\n", .{ "request failed", err });
            return;
        };
        if (upgraded) return;
    }
}

const Header = http.Header;
const json_headers = [_]Header{.{ .name = "content-type", .value = "application/json" }};

fn respondJson(request: *http.Server.Request, status: http.Status, body: []const u8) !void {
    try request.respond(body, .{ .status = status, .extra_headers = &json_headers });
}

fn respondError(gpa: std.mem.Allocator, request: *http.Server.Request, status: http.Status, msg: []const u8) !void {
    const body = try std.json.Stringify.valueAlloc(gpa, .{ .@"error" = msg }, .{});
    defer gpa.free(body);
    try respondJson(request, status, body);
}

/// Returns true when the connection became a WebSocket (and is finished).
fn handle(app: *App, request: *http.Server.Request, stream: Io.net.Stream) !bool {
    const gpa = app.gpa;
    // A request with neither content-length nor chunked encoding has no body
    // (std.http would otherwise read until the client hangs up)
    if (request.head.method.requestHasBody() and request.head.transfer_encoding == .none and
        request.head.content_length == null) request.head.content_length = 0;
    const target = request.head.target;
    const q = std.mem.indexOfScalar(u8, target, '?');
    const path = if (q) |p| target[0..p] else target;
    const method = request.head.method;
    std.debug.print("{t} {s}\n", .{ method, target });

    if (std.mem.eql(u8, path, "/")) {
        if (method != .GET and method != .HEAD) return methodNotAllowed(request, "GET, HEAD");
        const headers = [_]Header{
            .{ .name = "content-type", .value = "text/html; charset=utf-8" },
            .{ .name = "cache-control", .value = "no-cache" },
        };
        if (app.index_path) |p| {
            const page = Io.Dir.cwd().readFileAlloc(app.io, p, gpa, .limited(64 << 20)) catch |err| {
                std.debug.print("could not read {s}: {t}\n", .{ p, err });
                try request.respond("Internal Server Error", .{ .status = .internal_server_error });
                return false;
            };
            defer gpa.free(page);
            try request.respond(page, .{ .extra_headers = &headers });
        } else try request.respond(embedded_index, .{ .extra_headers = &headers });
    } else if (std.mem.eql(u8, path, "/robots.txt")) {
        if (method != .GET and method != .HEAD) return methodNotAllowed(request, "GET, HEAD");
        try request.respond("User-agent: *\nDisallow: /\n", .{
            .extra_headers = &.{.{ .name = "content-type", .value = "text/plain; charset=utf-8" }},
        });
    } else if (std.mem.eql(u8, path, "/info")) {
        if (method != .GET and method != .HEAD) return methodNotAllowed(request, "GET, HEAD");
        const body = try std.json.Stringify.valueAlloc(gpa, .{
            .device = app.engine.device,
            .languages = engine_mod.languages,
            .models = .{.{ .key = model_key, .id = model_id, .label = model_label, .status = "ready", .timestamps = app.engine.timestamps }},
        }, .{});
        defer gpa.free(body);
        try respondJson(request, .ok, body);
    } else if (std.mem.eql(u8, path, "/transcribe")) {
        if (method != .POST) return methodNotAllowed(request, "POST");
        try transcribeEndpoint(app, request);
    } else if (std.mem.eql(u8, path, "/live")) {
        switch (request.upgradeRequested()) {
            .websocket => |key| if (key) |k| {
                try liveEndpoint(app, request, stream, k, if (q) |p| target[p + 1 ..] else "");
                return true;
            },
            else => {},
        }
        try request.respond("Not Found", .{ .status = .not_found });
    } else {
        try request.respond("Not Found", .{ .status = .not_found });
    }
    return false;
}

fn methodNotAllowed(request: *http.Server.Request, allow: []const u8) !bool {
    try request.respond("Method Not Allowed", .{
        .status = .method_not_allowed,
        .extra_headers = &.{.{ .name = "allow", .value = allow }},
    });
    return false;
}

fn transcribeEndpoint(app: *App, request: *http.Server.Request) !void {
    const gpa = app.gpa;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    // Read the whole form (the head's strings are invalidated by reading the body)
    const content_type = try arena.dupe(u8, request.head.content_type orelse "");
    const body_reader = try request.readerExpectContinue(&.{});
    const body = body_reader.allocRemaining(arena, .limited(max_upload)) catch |err| switch (err) {
        error.StreamTooLong => return respondError(gpa, request, .payload_too_large, "Upload is too large"),
        else => |e| return e,
    };
    const fields: []const form.Field = if (form.boundary(content_type)) |b|
        form.parseMultipart(arena, body, b) catch &.{}
    else
        &.{};

    const upload = form.get(fields, "audio");
    if (upload == null or !upload.?.is_file) return respondError(gpa, request, .bad_request, "No audio file provided");
    const language: ?[]const u8 = if (form.get(fields, "language")) |f| (if (f.value.len > 0) f.value else null) else null;
    if (language) |l| if (!engine_mod.isLanguage(l))
        return respondError(gpa, request, .bad_request, try std.fmt.allocPrint(arena, "Unsupported language '{s}'", .{l}));
    const mode_str = if (form.get(fields, "mode")) |f| f.value else "verbatim";
    const mode = parseMode(mode_str) orelse
        return respondError(gpa, request, .bad_request, try std.fmt.allocPrint(arena, "Unsupported mode '{s}'", .{mode_str}));
    const timestamps = if (form.get(fields, "timestamps")) |f| std.mem.eql(u8, f.value, "1") else false;
    const key = if (form.get(fields, "model")) |f| (if (f.value.len > 0) f.value else model_key) else model_key;
    if (!std.mem.eql(u8, key, model_key))
        return respondError(gpa, request, .bad_request, try std.fmt.allocPrint(arena, "Unknown model '{s}'", .{key}));

    const decoded = decode.decodeAudio(gpa, app.io, upload.?.value) catch |err|
        return respondError(gpa, request, .internal_server_error, try std.fmt.allocPrint(arena, "Could not run ffmpeg: {t}", .{err}));
    const audio = switch (decoded) {
        .failed => |msg| {
            defer gpa.free(msg);
            return respondError(gpa, request, .bad_request, try std.fmt.allocPrint(arena, "Could not decode audio: {s}", .{msg}));
        },
        .samples => |s| s,
    };
    defer gpa.free(audio);
    if (audio.len < live.sample_rate / 10) return respondError(gpa, request, .bad_request, "Audio is too short");

    const timed = timestamps and app.engine.timestamps;
    const r = app.engine.transcribe(gpa, audio, language, mode, timed) catch |err|
        return respondError(gpa, request, .internal_server_error, try std.fmt.allocPrint(arena, "Transcription failed: {t}", .{err}));
    defer r.deinit(gpa);
    const out = try std.json.Stringify.valueAlloc(gpa, .{
        .text = r.text,
        .words = if (timed) r.words else null,
        .elapsed = r.elapsed,
        .model = model_key,
        .duration = @as(f64, @floatFromInt(audio.len)) / live.sample_rate,
    }, .{});
    defer gpa.free(out);
    try respondJson(request, .ok, out);
}

fn parseMode(s: []const u8) ?engine_mod.Mode {
    if (std.mem.eql(u8, s, "verbatim")) return .verbatim;
    if (std.mem.eql(u8, s, "clean")) return .clean;
    return null;
}

// ---------------------------------------------------------------------------
// /live WebSocket
// ---------------------------------------------------------------------------

const LiveConn = struct {
    app: *App,
    ws: *http.Server.WebSocket,
    session: *live.Session,
    write_mutex: Io.Mutex = .init,
    closed: std.atomic.Value(bool) = .init(false),

    fn send(c: *LiveConn, data: []const u8, op: http.Server.WebSocket.Opcode) !void {
        c.write_mutex.lockUncancelable(c.app.io);
        defer c.write_mutex.unlock(c.app.io);
        try c.ws.writeMessage(data, op);
    }

    fn close(c: *LiveConn, code: u16, reason: []const u8) void {
        var buf: [125]u8 = undefined;
        std.mem.writeInt(u16, buf[0..2], code, .big);
        const n = @min(reason.len, buf.len - 2);
        @memcpy(buf[2..][0..n], reason[0..n]);
        c.send(buf[0 .. 2 + n], .connection_close) catch {};
    }

    /// The receiving side, on its own thread: audio into the session until "stop" or disconnect.
    fn receive(c: *LiveConn) void {
        while (true) {
            const msg = c.ws.readSmallMessage() catch break;
            switch (msg.opcode) {
                .binary => if (msg.data.len > 0) c.session.feed(msg.data) catch break,
                .text => if (std.mem.eql(u8, msg.data, "stop")) {
                    c.session.stop();
                    return;
                },
                .ping => c.send(msg.data, .pong) catch break,
                else => {},
            }
        }
        c.closed.store(true, .release);
    }
};

fn liveEndpoint(app: *App, request: *http.Server.Request, stream: Io.net.Stream, key: []const u8, query: []const u8) !void {
    const gpa = app.gpa;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const language_param = try form.queryParam(arena, query, "language");
    const language: ?[]const u8 = if (language_param) |l| (if (l.len > 0) l else null) else null;
    const mode_str = (try form.queryParam(arena, query, "mode")) orelse "verbatim";
    const key_param = try form.queryParam(arena, query, "model");
    const mkey = if (key_param) |k| (if (k.len > 0) k else model_key) else model_key;

    var ws = try request.respondWebSocket(.{ .key = try arena.dupe(u8, key) });
    try ws.flush();

    var session: live.Session = .{
        .gpa = gpa,
        .io = app.io,
        .engine = &app.engine,
        .language = language,
        .mode = parseMode(mode_str) orelse .verbatim,
    };
    defer session.deinit();
    var conn: LiveConn = .{ .app = app, .ws = &ws, .session = &session };

    if ((language != null and !engine_mod.isLanguage(language.?)) or parseMode(mode_str) == null or
        !std.mem.eql(u8, mkey, model_key))
    {
        conn.close(1008, "Bad language or mode, or model not ready");
        return;
    }

    const receiver = try std.Thread.spawn(.{}, LiveConn.receive, .{&conn});
    defer {
        // Unblock the receiver if it is still waiting for the client
        stream.shutdown(app.io, .both) catch {};
        receiver.join();
    }

    var msg_arena_state = std.heap.ArenaAllocator.init(gpa);
    defer msg_arena_state.deinit();
    const msg_arena = msg_arena_state.allocator();
    var events: std.ArrayList(live.Event) = .empty;
    defer {
        live.freeEvents(gpa, &events);
        events.deinit(gpa);
    }
    while (!conn.closed.load(.acquire)) {
        live.freeEvents(gpa, &events);
        session.step(&events) catch |err| {
            std.debug.print("live: {t}\n", .{err});
            conn.close(1011, "Transcription failed");
            return;
        };
        for (events.items) |e| {
            const msg = try liveJson(msg_arena, e, session.audioTime());
            conn.send(msg, .text) catch return;
        }
        if (session.finished) {
            const done = try std.json.Stringify.valueAlloc(msg_arena, .{ .type = "done", .audio_time = session.audioTime() }, .{});
            conn.send(done, .text) catch return;
            conn.close(1000, "");
            return;
        }
        if (events.items.len == 0) app.io.sleep(.fromMilliseconds(50), .awake) catch {};
        _ = msg_arena_state.reset(.retain_capacity);
    }
}

fn liveJson(arena: std.mem.Allocator, e: live.Event, audio_time: f64) ![]u8 {
    var aw: Io.Writer.Allocating = .init(arena);
    var s: std.json.Stringify = .{ .writer = &aw.writer };
    try s.beginObject();
    try s.objectField("type");
    try s.write(@tagName(e.kind));
    try s.objectField("text");
    try s.write(e.text);
    if (e.kind == .final) {
        try s.objectField("words");
        try s.write(e.words);
    }
    if (e.elapsed) |el| {
        try s.objectField("elapsed");
        try s.write(el);
    }
    try s.objectField("audio_time");
    try s.write(audio_time);
    try s.endObject();
    return aw.toOwnedSlice();
}

test {
    _ = text;
    _ = form;
}
