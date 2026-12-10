const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    // Inference in a debug build is many times slower, so a plain `zig build` is optimized.
    // -Doptimize=debug gives a debug build.
    const optimize = b.option(std.builtin.Optimize, "optimize", "debug, safe, fast (default) or small") orelse
        switch (b.graph.release_mode) {
            .off, .any, .fast => std.builtin.Optimize.fast,
            .safe => .safe,
            .small => .small,
        };

    if (target.result.os.tag != .macos or target.result.cpu.arch != .aarch64)
        @panic("This needs Apple Silicon macOS: the model runs on Metal");

    // The engine is nanoattention's src/cohere, from a fork that adds word timestamps.
    // Its modules are put together here from the source files, because the "cohere"
    // name in nanoattention's own build is shared by a library and a program.
    const upstream = b.dependency("nanoattention", .{ .target = target, .optimize = optimize });
    const weights = b.createModule(.{
        .root_source_file = upstream.path("src/weights.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const objc_flags: []const []const u8 = &.{ "-std=c11", "-fno-objc-arc" };
    weights.addCSourceFile(.{ .file = upstream.path("src/metal.m"), .flags = objc_flags });
    weights.addCSourceFile(.{ .file = upstream.path("src/image.m"), .flags = objc_flags });
    for ([_][]const u8{ "Foundation", "Metal", "CoreGraphics", "ImageIO" }) |framework|
        weights.linkFramework(framework, .{});
    const wav = b.createModule(.{
        .root_source_file = upstream.path("src/parakeet/wav.zig"),
        .target = target,
        .optimize = optimize,
    });
    const engine_imports: []const std.Build.Module.Import = &.{
        .{ .name = "weights", .module = weights },
        .{ .name = "wav", .module = wav },
    };

    const cohere = b.createModule(.{
        .root_source_file = upstream.path("src/cohere/asr.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = engine_imports,
    });
    cohere.linkFramework("Accelerate", .{});

    // cohere-transcribe-server: the web server
    const server = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "cohere", .module = cohere }},
    });
    // The page is the same file server.py serves, compiled into the binary
    // (--index PATH serves a file from disk instead).
    server.addAnonymousImport("index.html", .{ .root_source_file = b.path("../index.html") });
    const server_exe = b.addExecutable(.{ .name = "cohere-transcribe-server", .root_module = server });
    b.installArtifact(server_exe);

    // cohere: nanoattention's command line tool, used here to convert the model
    const cli = b.createModule(.{
        .root_source_file = upstream.path("src/cohere/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = engine_imports,
    });
    cli.linkFramework("Accelerate", .{});
    const cli_exe = b.addExecutable(.{ .name = "cohere", .root_module = cli });
    b.installArtifact(cli_exe);

    const run = b.addRunArtifact(server_exe);
    run.step.dependOn(b.getInstallStep());
    run.addPassthruArgs();
    b.step("run", "Run the server: zig build run -- --checkpoint DIR").dependOn(&run.step);

    const convert = b.addRunArtifact(cli_exe);
    convert.addArg("convert");
    convert.addPassthruArgs();
    b.step("convert", "Convert the model: zig build convert -- HF_DIR OUT_DIR").dependOn(&convert.step);

    const test_step = b.step("test", "Run the server's and the engine's tests");
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server })).step);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = cli })).step);
}
