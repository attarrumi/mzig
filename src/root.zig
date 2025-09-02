const std = @import("std");
const math = std.math;
const Allocator = std.mem.Allocator;

// Matrix structure
pub const Matrix = struct {
    rows: usize,
    cols: usize,
    data: []f32,
    allocator: Allocator,

    const Self = @This();

    pub fn init(allocator: Allocator, rows: usize, cols: usize) !Self {
        const data = try allocator.alloc(f32, rows * cols);
        @memset(data, 0.0);
        return Self{
            .rows = rows,
            .cols = cols,
            .data = data,
            .allocator = allocator,
        };
    }

    pub fn initWithData(allocator: Allocator, rows: usize, cols: usize, data: []const f32) !Self {
        const matrix_data = try allocator.alloc(f32, rows * cols);
        @memcpy(matrix_data, data);
        return Self{
            .rows = rows,
            .cols = cols,
            .data = matrix_data,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *Self) void {
        self.allocator.free(self.data);
    }

    pub fn get(self: Self, row: usize, col: usize) f32 {
        return self.data[row * self.cols + col];
    }

    pub fn set(self: *Self, row: usize, col: usize, value: f32) void {
        self.data[row * self.cols + col] = value;
    }

    pub fn zeros(allocator: Allocator, rows: usize, cols: usize) !Self {
        return init(allocator, rows, cols);
    }

    pub fn eye(allocator: Allocator, size: usize) !Self {
        var matrix = try init(allocator, size, size);
        for (0..size) |i| {
            matrix.set(i, i, 1.0);
        }
        return matrix;
    }

    pub fn copy(self: Self, allocator: Allocator) !Self {
        return initWithData(allocator, self.rows, self.cols, self.data);
    }

    pub fn add(self: Self, other: Self, allocator: Allocator) !Self {
        var result = try init(allocator, self.rows, self.cols);
        for (0..self.data.len) |i| {
            result.data[i] = self.data[i] + other.data[i];
        }
        return result;
    }

    pub fn sub(self: Self, other: Self, allocator: Allocator) !Self {
        var result = try init(allocator, self.rows, self.cols);
        for (0..self.data.len) |i| {
            result.data[i] = self.data[i] - other.data[i];
        }
        return result;
    }

    pub fn mul(self: Self, other: Self, allocator: Allocator) !Self {
        var result = try init(allocator, self.rows, other.cols);
        for (0..self.rows) |i| {
            for (0..other.cols) |j| {
                var sum: f32 = 0;
                for (0..self.cols) |k| {
                    sum += self.get(i, k) * other.get(k, j);
                }
                result.set(i, j, sum);
            }
        }
        return result;
    }

    pub fn scale(self: Self, scalar: f32, allocator: Allocator) !Self {
        var result = try init(allocator, self.rows, self.cols);
        for (0..self.data.len) |i| {
            result.data[i] = self.data[i] * scalar;
        }
        return result;
    }

    pub fn transpose(self: Self, allocator: Allocator) !Self {
        var result = try init(allocator, self.cols, self.rows);
        for (0..self.rows) |i| {
            for (0..self.cols) |j| {
                result.set(j, i, self.get(i, j));
            }
        }
        return result;
    }

    pub fn getColumn(self: Self, col: usize, allocator: Allocator) !Self {
        var result = try init(allocator, self.rows, 1);
        for (0..self.rows) |i| {
            result.set(i, 0, self.get(i, col));
        }
        return result;
    }

    pub fn setColumn(self: *Self, col: usize, column: Self) void {
        for (0..self.rows) |i| {
            self.set(i, col, column.get(i, 0));
        }
    }

    pub fn inverse(self: Self, allocator: Allocator) !Self {
        var augmented = try init(allocator, self.rows, 2 * self.cols);
        defer augmented.deinit();

        // Create augmented matrix [A|I]
        for (0..self.rows) |i| {
            for (0..self.cols) |j| {
                augmented.set(i, j, self.get(i, j));
                if (i == j) {
                    augmented.set(i, j + self.cols, 1.0);
                } else {
                    augmented.set(i, j + self.cols, 0.0);
                }
            }
        }

        // Gauss-Jordan elimination
        for (0..self.rows) |i| {
            const pivot = augmented.get(i, i);
            if (@abs(pivot) < 1e-10) return error.SingularMatrix;

            for (0..2 * self.cols) |j| {
                augmented.set(i, j, augmented.get(i, j) / pivot);
            }

            for (0..self.rows) |k| {
                if (k != i) {
                    const factor = augmented.get(k, i);
                    for (0..2 * self.cols) |j| {
                        const val = augmented.get(k, j) - factor * augmented.get(i, j);
                        augmented.set(k, j, val);
                    }
                }
            }
        }

        var result = try init(allocator, self.rows, self.cols);
        for (0..self.rows) |i| {
            for (0..self.cols) |j| {
                result.set(i, j, augmented.get(i, j + self.cols));
            }
        }

        return result;
    }

    pub fn cholesky(self: Self, allocator: Allocator) !Self {
        var L = try zeros(allocator, self.rows, self.cols);

        for (0..self.rows) |i| {
            for (0..i + 1) |j| {
                if (i == j) {
                    var sum: f32 = 0;
                    for (0..j) |k| {
                        const val = L.get(j, k);
                        sum += val * val;
                    }
                    L.set(i, j, @sqrt(self.get(i, i) - sum));
                } else {
                    var sum: f32 = 0;
                    for (0..j) |k| {
                        sum += L.get(i, k) * L.get(j, k);
                    }
                    L.set(i, j, (self.get(i, j) - sum) / L.get(j, j));
                }
            }
        }

        return L;
    }
};
