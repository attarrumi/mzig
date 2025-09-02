zig fetch --save https://github.com/attarrumi/mzig/archive/refs/heads/main.zip

const matzig = b.dependency("mzig", .{ .target = target, .optimize = optimize, });

exe.root_module.addImport("mzig", matzig.module("mzig"));
