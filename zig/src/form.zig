//! Just enough multipart/form-data and query-string parsing for the page's requests.
const std = @import("std");

pub const Field = struct {
    name: []const u8,
    value: []const u8,
    is_file: bool,
};

/// The boundary parameter of a multipart/form-data content type, or null.
pub fn boundary(content_type: []const u8) ?[]const u8 {
    var it = std.mem.splitScalar(u8, content_type, ';');
    const kind = std.mem.trim(u8, it.next() orelse return null, " \t");
    if (!std.ascii.eqlIgnoreCase(kind, "multipart/form-data")) return null;
    while (it.next()) |param| {
        const p = std.mem.trim(u8, param, " \t");
        if (p.len > 9 and std.ascii.eqlIgnoreCase(p[0..9], "boundary=")) {
            const v = p[9..];
            if (v.len >= 2 and v[0] == '"' and v[v.len - 1] == '"') return v[1 .. v.len - 1];
            return v;
        }
    }
    return null;
}

/// Parses the fields of a multipart body. Slices point into `body`.
pub fn parseMultipart(gpa: std.mem.Allocator, body: []const u8, bnd: []const u8) ![]Field {
    var fields: std.ArrayList(Field) = .empty;
    errdefer fields.deinit(gpa);
    const delim = try std.mem.concat(gpa, u8, &.{ "--", bnd });
    defer gpa.free(delim);
    const next_delim = try std.mem.concat(gpa, u8, &.{ "\r\n--", bnd });
    defer gpa.free(next_delim);

    var at = (std.mem.indexOf(u8, body, delim) orelse return error.BadMultipart) + delim.len;
    while (true) {
        if (std.mem.startsWith(u8, body[at..], "--")) break; // closing delimiter
        if (!std.mem.startsWith(u8, body[at..], "\r\n")) return error.BadMultipart;
        at += 2;
        const head_end = std.mem.indexOfPos(u8, body, at, "\r\n\r\n") orelse return error.BadMultipart;
        const head = body[at..head_end];
        const content_start = head_end + 4;
        const content_end = std.mem.indexOfPos(u8, body, content_start, next_delim) orelse return error.BadMultipart;

        var name: ?[]const u8 = null;
        var is_file = false;
        var lines = std.mem.splitSequence(u8, head, "\r\n");
        while (lines.next()) |line| {
            const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
            if (!std.ascii.eqlIgnoreCase(std.mem.trim(u8, line[0..colon], " \t"), "content-disposition")) continue;
            var params = std.mem.splitScalar(u8, line[colon + 1 ..], ';');
            while (params.next()) |raw| {
                const p = std.mem.trim(u8, raw, " \t");
                const eq = std.mem.indexOfScalar(u8, p, '=') orelse continue;
                const key = p[0..eq];
                var val = p[eq + 1 ..];
                if (val.len >= 2 and val[0] == '"' and val[val.len - 1] == '"') val = val[1 .. val.len - 1];
                if (std.ascii.eqlIgnoreCase(key, "name")) name = val;
                if (std.ascii.eqlIgnoreCase(key, "filename")) is_file = true;
            }
        }
        if (name) |n| try fields.append(gpa, .{ .name = n, .value = body[content_start..content_end], .is_file = is_file });
        at = content_end + next_delim.len;
    }
    return fields.toOwnedSlice(gpa);
}

/// The last field with this name (Starlette's FormData.get).
pub fn get(fields: []const Field, name: []const u8) ?Field {
    var found: ?Field = null;
    for (fields) |f| if (std.mem.eql(u8, f.name, name)) {
        found = f;
    };
    return found;
}

/// The last value of a query parameter, percent-decoded into `arena` memory.
pub fn queryParam(arena: std.mem.Allocator, query: []const u8, name: []const u8) !?[]const u8 {
    var found: ?[]const u8 = null;
    var it = std.mem.splitScalar(u8, query, '&');
    while (it.next()) |pair| {
        if (pair.len == 0) continue;
        const eq = std.mem.indexOfScalar(u8, pair, '=');
        const k = try decode(arena, if (eq) |e| pair[0..e] else pair);
        if (!std.mem.eql(u8, k, name)) continue;
        found = try decode(arena, if (eq) |e| pair[e + 1 ..] else "");
    }
    return found;
}

fn decode(arena: std.mem.Allocator, s: []const u8) ![]u8 {
    const buf = try arena.dupe(u8, s);
    for (buf) |*c| if (c.* == '+') {
        c.* = ' ';
    };
    return std.Uri.percentDecodeInPlace(buf);
}

test parseMultipart {
    const body = "--XX\r\nContent-Disposition: form-data; name=\"audio\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\nRIFF\r\n--\r\n--XX\r\n" ++
        "Content-Disposition: form-data; name=\"mode\"\r\n\r\nclean\r\n--XX--\r\n";
    const fields = try parseMultipart(std.testing.allocator, body, boundary("multipart/form-data; boundary=XX").?);
    defer std.testing.allocator.free(fields);
    try std.testing.expectEqual(2, fields.len);
    try std.testing.expectEqualStrings("RIFF\r\n--", get(fields, "audio").?.value);
    try std.testing.expect(get(fields, "audio").?.is_file);
    try std.testing.expectEqualStrings("clean", get(fields, "mode").?.value);
}
