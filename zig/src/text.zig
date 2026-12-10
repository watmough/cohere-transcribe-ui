//! Small text helpers ported from server.py (decapitalize, matching_prefix, CJK test).
//! Unicode handling is limited: case mapping covers ASCII, Latin-1 and Greek,
//! which is enough for the 14 languages' first letters in practice.
const std = @import("std");

pub fn strip(s: []const u8) []const u8 {
    return std.mem.trim(u8, s, " \t\r\n\x0b\x0c");
}

fn isUpper(cp: u21) bool {
    return switch (cp) {
        'A'...'Z', 0xC0...0xD6, 0xD8...0xDE, 0x391...0x3A9, 0x410...0x42F => true,
        else => false,
    };
}

fn isLower(cp: u21) bool {
    return switch (cp) {
        'a'...'z', 0xDF...0xF6, 0xF8...0xFF, 0x3AC...0x3CE, 0x430...0x44F => true,
        else => false,
    };
}

fn toLower(cp: u21) u21 {
    return switch (cp) {
        'A'...'Z', 0xC0...0xD6, 0xD8...0xDE, 0x391...0x3A9, 0x410...0x42F => cp + 32,
        else => cp,
    };
}

fn isCjk(cp: u21) bool {
    return (cp >= 0x3040 and cp <= 0x30FF) or (cp >= 0x3400 and cp <= 0x9FFF);
}

/// Python's re `[^\w']` approximated: ASCII letters, digits, _ and ' are word
/// characters, and so is any non-ASCII code point outside the common
/// punctuation blocks.
fn isWordChar(cp: u21) bool {
    if (cp < 0x80) return std.ascii.isAlphanumeric(@intCast(cp)) or cp == '_' or cp == '\'';
    return switch (cp) {
        0xA0...0xBF, 0xD7, 0xF7, 0x2000...0x206F, 0x3000...0x303F, 0xFF01...0xFF0F, 0xFF1A...0xFF20 => false,
        else => true,
    };
}

pub fn hasCjk(s: []const u8) bool {
    var it = (std.unicode.Utf8View.init(s) catch return false).iterator();
    while (it.nextCodepoint()) |cp| if (isCjk(cp)) return true;
    return false;
}

fn firstCp(s: []const u8) ?u21 {
    var it = (std.unicode.Utf8View.init(s) catch return null).iterator();
    return it.nextCodepoint();
}

fn lastCp(s: []const u8) ?u21 {
    var i = s.len;
    while (i > 0) {
        i -= 1;
        if (s[i] & 0xC0 != 0x80) return firstCp(s[i..]);
    }
    return null;
}

/// server.py's join_words: spaces between words, except between two CJK characters.
pub fn joinWords(gpa: std.mem.Allocator, words: anytype) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    for (words) |w| {
        if (out.items.len > 0) {
            const a = firstCp(w.text);
            const b = lastCp(out.items);
            if (!(a != null and b != null and isCjk(a.?) and isCjk(b.?))) try out.append(gpa, ' ');
        }
        try out.appendSlice(gpa, w.text);
    }
    return out.toOwnedSlice(gpa);
}

test joinWords {
    const W = struct { text: []const u8 };
    const got = try joinWords(std.testing.allocator, [_]W{ .{ .text = "Hello" }, .{ .text = "world." }, .{ .text = "これ" }, .{ .text = "は" } });
    defer std.testing.allocator.free(got);
    try std.testing.expectEqualStrings("Hello world. これは", got);
}

/// re.search(r"[.!?。？！]$", text)
pub fn endsSentence(s: []const u8) bool {
    for ([_][]const u8{ ".", "!", "?", "。", "？", "！" }) |p| if (std.mem.endsWith(u8, s, p)) return true;
    return false;
}

fn appendCp(gpa: std.mem.Allocator, out: *std.ArrayList(u8), cp: u21) !void {
    var buf: [4]u8 = undefined;
    const n = std.unicode.utf8Encode(cp, &buf) catch return;
    try out.appendSlice(gpa, buf[0..n]);
}

/// re.sub(r"[^\w']", "", word).lower()
pub fn bare(gpa: std.mem.Allocator, word: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var it = (std.unicode.Utf8View.init(word) catch return out.toOwnedSlice(gpa)).iterator();
    while (it.nextCodepoint()) |cp| if (isWordChar(cp)) try appendCp(gpa, &out, toLower(cp));
    return out.toOwnedSlice(gpa);
}

/// Lowercase the first letter of text that continues an unfinished sentence.
/// The caller owns the result.
pub fn decapitalize(gpa: std.mem.Allocator, text: []const u8) ![]u8 {
    const first = if (std.mem.indexOfScalar(u8, text, ' ')) |i| text[0..i] else text;
    const view = std.unicode.Utf8View.init(first) catch return gpa.dupe(u8, text);
    var it = view.iterator();
    const c0 = it.nextCodepoint() orelse return gpa.dupe(u8, text);
    const len0 = it.i;
    const c1 = it.nextCodepoint() orelse return gpa.dupe(u8, text);
    if (isUpper(c0) and isLower(c1) and !std.mem.startsWith(u8, first, "I'")) {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);
        try appendCp(gpa, &out, toLower(c0));
        try out.appendSlice(gpa, text[len0..]);
        return out.toOwnedSlice(gpa);
    }
    return gpa.dupe(u8, text);
}

/// The first words of `whole` that say the same as `head`, a transcript of its
/// first part, joined with spaces; null if none match. Caller owns the result.
pub fn matchingPrefix(gpa: std.mem.Allocator, whole_text: []const u8, head_text: []const u8) !?[]u8 {
    var whole: std.ArrayList([]const u8) = .empty;
    defer whole.deinit(gpa);
    var head: std.ArrayList([]const u8) = .empty;
    defer head.deinit(gpa);
    var it = std.mem.tokenizeAny(u8, whole_text, " \t\r\n\x0b\x0c");
    while (it.next()) |w| try whole.append(gpa, w);
    it = std.mem.tokenizeAny(u8, head_text, " \t\r\n\x0b\x0c");
    while (it.next()) |w| try head.append(gpa, w);
    if (head.items.len == 0) return null;

    const last = try bare(gpa, head.items[head.items.len - 1]);
    defer gpa.free(last);
    const h: isize = @intCast(head.items.len);
    // Nearest first; on a tie the shorter prefix (Python's stable sort of range(h-2, h+3))
    for ([_]isize{ 0, -1, 1, -2, 2 }) |d| {
        const n = h + d;
        if (n <= 0 or n > @as(isize, @intCast(whole.items.len))) continue;
        const nu: usize = @intCast(n);
        const w = try bare(gpa, whole.items[nu - 1]);
        defer gpa.free(w);
        if (std.mem.eql(u8, w, last)) return try std.mem.join(gpa, " ", whole.items[0..nu]);
    }
    return null;
}

test matchingPrefix {
    const gpa = std.testing.allocator;
    const r = (try matchingPrefix(gpa, "Some dive to catch their prey, while others swim.", "Some dive to catch their prey.")).?;
    defer gpa.free(r);
    try std.testing.expectEqualStrings("Some dive to catch their prey,", r);
    try std.testing.expect((try matchingPrefix(gpa, "a b c", "x y z")) == null);
    const r2 = (try matchingPrefix(gpa, "one two three four five", "one three four.")).?;
    defer gpa.free(r2);
    try std.testing.expectEqualStrings("one two three four", r2);
}

test decapitalize {
    const gpa = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "While others swim", "while others swim" },
        .{ "I'm here", "I'm here" },
        .{ "NASA said", "NASA said" },
        .{ "A", "A" },
        .{ "Él dijo", "él dijo" },
    };
    for (cases) |c| {
        const got = try decapitalize(gpa, c[0]);
        defer gpa.free(got);
        try std.testing.expectEqualStrings(c[1], got);
    }
    try std.testing.expect(hasCjk("これは"));
    try std.testing.expect(!hasCjk("hello"));
    try std.testing.expect(endsSentence("done。"));
}
