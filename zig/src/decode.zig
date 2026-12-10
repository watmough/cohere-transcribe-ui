//! Decode any audio/video format ffmpeg understands to 16 kHz mono float32,
//! as decode_audio in server.py: the upload goes to ffmpeg's stdin and raw
//! f32le samples come back on its stdout.
const std = @import("std");
const Io = std.Io;

pub const Result = union(enum) {
    samples: []f32,
    /// ffmpeg's error message (caller frees)
    failed: []u8,
};

fn feed(io: Io, file: Io.File, data: []const u8) void {
    // A write error means ffmpeg stopped reading (bad input): it reports why on stderr.
    file.writeStreamingAll(io, data) catch {};
    file.close(io);
}

pub fn decodeAudio(gpa: std.mem.Allocator, io: Io, data: []const u8) !Result {
    var child = try std.process.spawn(io, .{
        .argv = &.{ "ffmpeg", "-nostdin", "-loglevel", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", "16000", "pipe:1" },
        .stdin = .pipe,
        .stdout = .pipe,
        .stderr = .pipe,
    });
    defer if (child.id != null) child.kill(io);

    const stdin = child.stdin.?;
    child.stdin = null;
    const writer = try std.Thread.spawn(.{}, feed, .{ io, stdin, data });
    var joined = false;
    defer if (!joined) writer.join();

    var mr_buffer: Io.File.MultiReader.Buffer(2) = undefined;
    var mr: Io.File.MultiReader = undefined;
    mr.init(gpa, io, mr_buffer.toStreams(), &.{ child.stdout.?, child.stderr.? });
    defer mr.deinit();
    while (mr.fill(64 * 1024, .none)) |_| {} else |err| switch (err) {
        error.EndOfStream => {},
        else => |e| return e,
    }
    try mr.checkAnyError();
    writer.join();
    joined = true;
    const term = try child.wait(io);

    const out = try mr.toOwnedSlice(0);
    defer gpa.free(out);
    const err_text = try mr.toOwnedSlice(1);
    if (!(term == .exited and term.exited == 0)) {
        const trimmed = std.mem.trim(u8, err_text, " \t\r\n");
        if (trimmed.len == 0) {
            gpa.free(err_text);
            return .{ .failed = try gpa.dupe(u8, "ffmpeg failed") };
        }
        const msg = try gpa.dupe(u8, trimmed);
        gpa.free(err_text);
        return .{ .failed = msg };
    }
    gpa.free(err_text);
    const samples = try gpa.alloc(f32, out.len / 4);
    for (samples, 0..) |*s, i| s.* = @bitCast(std.mem.readInt(u32, out[i * 4 ..][0..4], .little));
    return .{ .samples = samples };
}
