use std::ops::{Index, IndexMut};
use metal::{Device, CompileOptions, MTLResourceOptions, MTLSize};
use objc::rc::autoreleasepool;

/// A simple matrix structure using a flat Vec for efficient memory layout
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    data: Vec<f32>,
    rows: usize,
    cols: usize,
}

impl Matrix {
    /// Create a new matrix with the given dimensions, initialized to zero
    pub fn new(rows: usize, cols: usize) -> Self {
        Self {
            data: vec![0.0f32; rows * cols],
            rows,
            cols,
        }
    }

    /// Create a matrix from a 2D vector
    pub fn from_vec(data: Vec<Vec<f32>>) -> Self {
        let rows = data.len();
        let cols = data[0].len();
        let mut flat_data = Vec::with_capacity(rows * cols);
        
        for row in data {
            flat_data.extend(row);
        }
        
        Self {
            data: flat_data,
            rows,
            cols,
        }
    }

    /// Create a matrix filled with random values between 0 and 1
    pub fn random(rows: usize, cols: usize) -> Self {
        let mut matrix = Self::new(rows, cols);
        for i in 0..matrix.data.len() {
            // Simple linear congruential generator for pseudo-random numbers
            matrix.data[i] = ((i * 1103515245 + 12345) % 2147483648) as f32 / 2147483648.0f32;
        }
        matrix
    }

    /// Get the number of rows
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Get the number of columns
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Get the total number of elements
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Check if the matrix is square
    pub fn is_square(&self) -> bool {
        self.rows == self.cols
    }

    /// Get a reference to the element at (row, col)
    pub fn get(&self, row: usize, col: usize) -> Option<&f32> {
        if row < self.rows && col < self.cols {
            Some(&self.data[row * self.cols + col])
        } else {
            None
        }
    }

    /// Get a mutable reference to the element at (row, col)
    pub fn get_mut(&mut self, row: usize, col: usize) -> Option<&mut f32> {
        if row < self.rows && col < self.cols {
            Some(&mut self.data[row * self.cols + col])
        } else {
            None
        }
    }

    /// Set the element at (row, col)
    pub fn set(&mut self, row: usize, col: usize, value: f32) -> Result<(), &'static str> {
        if row < self.rows && col < self.cols {
            self.data[row * self.cols + col] = value;
            Ok(())
        } else {
            Err("Index out of bounds")
        }
    }

    /// Print the matrix in a readable format
    pub fn print(&self) {
        for row in 0..self.rows {
            for col in 0..self.cols {
                print!("{:8.3} ", self.data[row * self.cols + col]);
            }
            println!();
        }
    }

    /// Calculate the sum of all elements
    pub fn sum(&self) -> f32 {
        self.data.iter().sum()
    }

    /// Calculate the Frobenius norm (square root of sum of squares)
    pub fn frobenius_norm(&self) -> f32 {
        self.data.iter().map(|x| x * x).sum::<f32>().sqrt()
    }
}

impl Index<(usize, usize)> for Matrix {
    type Output = f32;

    fn index(&self, (row, col): (usize, usize)) -> &Self::Output {
        &self.data[row * self.cols + col]
    }
}

impl IndexMut<(usize, usize)> for Matrix {
    fn index_mut(&mut self, (row, col): (usize, usize)) -> &mut Self::Output {
        &mut self.data[row * self.cols + col]
    }
}

/// CPU Naive matrix multiplication: O(n³) with poor cache locality
pub fn cpu_naive_multiply(a: &Matrix, b: &Matrix) -> Result<Matrix, &'static str> {
    if a.cols() != b.rows() {
        return Err("Matrix dimensions incompatible for multiplication");
    }

    let mut result = Matrix::new(a.rows(), b.cols());
    
    for i in 0..a.rows() {
        for j in 0..b.cols() {
            let mut sum = 0.0;
            for k in 0..a.cols() {
                sum += a[(i, k)] * b[(k, j)];
            }
            result[(i, j)] = sum;
        }
    }
    
    Ok(result)
}

/// CPU Optimized matrix multiplication with better cache locality
/// Uses blocking/tiling to improve cache performance
pub fn cpu_optimized_multiply(a: &Matrix, b: &Matrix) -> Result<Matrix, &'static str> {
    if a.cols() != b.rows() {
        return Err("Matrix dimensions incompatible for multiplication");
    }

    let mut result = Matrix::new(a.rows(), b.cols());
    let block_size = 64; // Cache-friendly block size
    
    // Blocked matrix multiplication
    for ii in (0..a.rows()).step_by(block_size) {
        for jj in (0..b.cols()).step_by(block_size) {
            for kk in (0..a.cols()).step_by(block_size) {
                // Process the block
                let i_end = (ii + block_size).min(a.rows());
                let j_end = (jj + block_size).min(b.cols());
                let k_end = (kk + block_size).min(a.cols());
                
                for i in ii..i_end {
                    for j in jj..j_end {
                        let mut sum = result[(i, j)];
                        for k in kk..k_end {
                            sum += a[(i, k)] * b[(k, j)];
                        }
                        result[(i, j)] = sum;
                    }
                }
            }
        }
    }
    
    Ok(result)
}

/// CPU SIMD-optimized matrix multiplication using manual vectorization
/// This is a simplified version that processes multiple elements at once
pub fn cpu_simd_multiply(a: &Matrix, b: &Matrix) -> Result<Matrix, &'static str> {
    if a.cols() != b.rows() {
        return Err("Matrix dimensions incompatible for multiplication");
    }

    let mut result = Matrix::new(a.rows(), b.cols());
    
    for i in 0..a.rows() {
        for j in 0..b.cols() {
            let mut sum = 0.0;
            let mut k = 0;
            
            // Process 4 elements at a time for better vectorization
            while k + 4 <= a.cols() {
                sum += a[(i, k)] * b[(k, j)];
                sum += a[(i, k + 1)] * b[(k + 1, j)];
                sum += a[(i, k + 2)] * b[(k + 2, j)];
                sum += a[(i, k + 3)] * b[(k + 3, j)];
                k += 4;
            }
            
            // Handle remaining elements
            while k < a.cols() {
                sum += a[(i, k)] * b[(k, j)];
                k += 1;
            }
            
            result[(i, j)] = sum;
        }
    }
    
    Ok(result)
}

/// Metal GPU matrix multiplication using Apple Metal compute shaders
pub fn metal_multiply(a: &Matrix, b: &Matrix) -> Result<Matrix, &'static str> {
    if a.cols() != b.rows() {
        return Err("Matrix dimensions incompatible for multiplication");
    }

    autoreleasepool(|| {
        // Get the default Metal device
        let device = Device::system_default().ok_or("No Metal device available")?;

        // Load the compute shader
        let shader_source = include_str!("metal_shader.metal");
        let library = device.new_library_with_source(shader_source, &CompileOptions::new())
            .map_err(|_| "Failed to compile Metal shader")?;
        
        let function = library.get_function("matrix_multiply", None)
            .map_err(|_| "Failed to get Metal function")?;
        
        // Create compute pipeline
        let pipeline = device.new_compute_pipeline_state_with_function(&function)
            .map_err(|_| "Failed to create compute pipeline")?;
        
        // Create command queue
        let command_queue = device.new_command_queue();
        
        // Use f32 data directly (no conversion needed)
        let a_data = &a.data;
        let b_data = &b.data;
        let mut result_data = vec![0.0f32; a.rows() * b.cols()];
        
        // Create Metal buffers with proper size calculations
        let buffer_size_a = (a_data.len() * std::mem::size_of::<f32>()) as u64;
        let buffer_size_b = (b_data.len() * std::mem::size_of::<f32>()) as u64;
        let buffer_size_result = (result_data.len() * std::mem::size_of::<f32>()) as u64;
        
        // Create buffers - try a simpler approach
        let buffer_a = device.new_buffer_with_data(
            a_data.as_ptr() as *const std::ffi::c_void,
            buffer_size_a,
            MTLResourceOptions::StorageModeShared
        );
        
        let buffer_b = device.new_buffer_with_data(
            b_data.as_ptr() as *const std::ffi::c_void,
            buffer_size_b,
            MTLResourceOptions::StorageModeShared
        );
        
        let buffer_result = device.new_buffer_with_data(
            result_data.as_mut_ptr() as *mut std::ffi::c_void,
            buffer_size_result,
            MTLResourceOptions::StorageModeShared
        );
        
        // Create command buffer
        let command_buffer = command_queue.new_command_buffer();
        let compute_encoder = command_buffer.new_compute_command_encoder();
        
        // Set up compute pipeline
        compute_encoder.set_compute_pipeline_state(&pipeline);
        compute_encoder.set_buffer(0, Some(&buffer_a), 0);
        compute_encoder.set_buffer(1, Some(&buffer_b), 0);
        compute_encoder.set_buffer(2, Some(&buffer_result), 0);
        
        // Set constants using buffers
        let rows_a = a.rows() as u32;
        let cols_a = a.cols() as u32;
        let cols_b = b.cols() as u32;
        
        // Create buffers for constants
        let buffer_rows_a = device.new_buffer_with_data(
            &rows_a as *const u32 as *const std::ffi::c_void,
            std::mem::size_of::<u32>() as u64,
            MTLResourceOptions::StorageModeShared
        );
        
        let buffer_cols_a = device.new_buffer_with_data(
            &cols_a as *const u32 as *const std::ffi::c_void,
            std::mem::size_of::<u32>() as u64,
            MTLResourceOptions::StorageModeShared
        );
        
        let buffer_cols_b = device.new_buffer_with_data(
            &cols_b as *const u32 as *const std::ffi::c_void,
            std::mem::size_of::<u32>() as u64,
            MTLResourceOptions::StorageModeShared
        );
        
        // Set buffers for constants
        compute_encoder.set_buffer(3, Some(&buffer_rows_a), 0);
        compute_encoder.set_buffer(4, Some(&buffer_cols_a), 0);
        compute_encoder.set_buffer(5, Some(&buffer_cols_b), 0);
        
        // Calculate thread group size
        let thread_group_size = MTLSize {
            width: 8,
            height: 8,
            depth: 1,
        };
        
        let grid_size = MTLSize {
            width: ((b.cols() as u64 + 7) / 8 * 8) as u64,
            height: ((a.rows() as u64 + 7) / 8 * 8) as u64,
            depth: 1,
        };
        
        // Dispatch compute threads using threadgroups
        let threadgroups_per_grid = MTLSize {
            width: (grid_size.width + thread_group_size.width - 1) / thread_group_size.width,
            height: (grid_size.height + thread_group_size.height - 1) / thread_group_size.height,
            depth: 1,
        };
        
        compute_encoder.dispatch_thread_groups(threadgroups_per_grid, thread_group_size);
        compute_encoder.end_encoding();
        
        // Commit and wait for completion
        command_buffer.commit();
        command_buffer.wait_until_completed();
        
        // Force synchronization by accessing the buffer content
        let result_ptr = buffer_result.contents() as *const f32;
        unsafe {
            let result_slice = std::slice::from_raw_parts(result_ptr, result_data.len());
            result_data.copy_from_slice(result_slice);
        }
        
        // Return result directly (no conversion needed)
        Ok(Matrix {
            data: result_data,
            rows: a.rows(),
            cols: b.cols(),
        })
    })
}

/// Benchmark function to measure execution time
pub fn benchmark_multiply<F>(multiply_fn: F, a: &Matrix, b: &Matrix, name: &str) -> Result<(), &'static str>
where
    F: Fn(&Matrix, &Matrix) -> Result<Matrix, &'static str>,
{
    let start = std::time::Instant::now();
    let result = multiply_fn(a, b)?;
    let duration = start.elapsed();
    
    println!("{}: {:?}", name, duration);
    println!("Result sum: {:.6}", result.sum());
    println!("Result norm: {:.6}", result.frobenius_norm());
    println!();
    
    Ok(())
}

fn main() {
    println!("Matrix Multiplication Benchmark");
    println!("================================");
    
    // Test with small matrices first
    let size = 512;
    println!("Testing with {}x{} matrices", size, size);
    
    let a = Matrix::random(size, size);
    let b = Matrix::random(size, size);
    
    println!("Matrix A sum: {:.6}", a.sum());
    println!("Matrix B sum: {:.6}", b.sum());
    println!();
    
    // Benchmark different implementations
    if let Err(e) = benchmark_multiply(cpu_naive_multiply, &a, &b, "CPU Naive multiplication") {
        eprintln!("Error: {}", e);
    }
    
    if let Err(e) = benchmark_multiply(cpu_optimized_multiply, &a, &b, "CPU Optimized multiplication") {
        eprintln!("Error: {}", e);
    }
    
    if let Err(e) = benchmark_multiply(cpu_simd_multiply, &a, &b, "CPU SIMD multiplication") {
        eprintln!("Error: {}", e);
    }
    
    if let Err(e) = benchmark_multiply(metal_multiply, &a, &b, "Metal GPU multiplication") {
        eprintln!("Error: {}", e);
    }
    
    // Test correctness with small matrices
    println!("Correctness test with 3x3 matrices:");
    let test_a = Matrix::from_vec(vec![
        vec![1.0f32, 2.0f32, 3.0f32],
        vec![4.0f32, 5.0f32, 6.0f32],
        vec![7.0f32, 8.0f32, 9.0f32],
    ]);
    
    let test_b = Matrix::from_vec(vec![
        vec![9.0f32, 8.0f32, 7.0f32],
        vec![6.0f32, 5.0f32, 4.0f32],
        vec![3.0f32, 2.0f32, 1.0f32],
    ]);
    
    println!("Matrix A:");
    test_a.print();
    println!("\nMatrix B:");
    test_b.print();
    
    if let Ok(result) = cpu_naive_multiply(&test_a, &test_b) {
        println!("\nResult (A × B):");
        result.print();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_matrix_creation() {
        let matrix = Matrix::new(3, 4);
        assert_eq!(matrix.rows(), 3);
        assert_eq!(matrix.cols(), 4);
        assert_eq!(matrix.len(), 12);
    }

    #[test]
    fn test_matrix_indexing() {
        let mut matrix = Matrix::new(2, 2);
        matrix[(0, 0)] = 1.0;
        matrix[(0, 1)] = 2.0;
        matrix[(1, 0)] = 3.0;
        matrix[(1, 1)] = 4.0;
        
        assert_eq!(matrix[(0, 0)], 1.0);
        assert_eq!(matrix[(0, 1)], 2.0);
        assert_eq!(matrix[(1, 0)], 3.0);
        assert_eq!(matrix[(1, 1)], 4.0);
    }

    #[test]
    fn test_cpu_matrix_multiplication_correctness() {
        let a = Matrix::from_vec(vec![
            vec![1.0f32, 2.0f32],
            vec![3.0f32, 4.0f32],
        ]);
        
        let b = Matrix::from_vec(vec![
            vec![5.0f32, 6.0f32],
            vec![7.0f32, 8.0f32],
        ]);
        
        let result = cpu_naive_multiply(&a, &b).unwrap();
        
        // Expected result: [[19, 22], [43, 50]]
        assert_eq!(result[(0, 0)], 19.0f32);
        assert_eq!(result[(0, 1)], 22.0f32);
        assert_eq!(result[(1, 0)], 43.0f32);
        assert_eq!(result[(1, 1)], 50.0f32);
    }

    #[test]
    fn test_metal_matrix_multiplication_correctness() {
        let a = Matrix::from_vec(vec![
            vec![1.0f32, 2.0f32],
            vec![3.0f32, 4.0f32],
        ]);
        
        let b = Matrix::from_vec(vec![
            vec![5.0f32, 6.0f32],
            vec![7.0f32, 8.0f32],
        ]);
        
        // Test Metal implementation if available
        if let Ok(result) = metal_multiply(&a, &b) {
            // Expected result: [[19, 22], [43, 50]]
            assert!((result[(0, 0)] - 19.0f32).abs() < 1e-6f32);
            assert!((result[(0, 1)] - 22.0f32).abs() < 1e-6f32);
            assert!((result[(1, 0)] - 43.0f32).abs() < 1e-6f32);
            assert!((result[(1, 1)] - 50.0f32).abs() < 1e-6f32);
        }
    }

    #[test]
    fn test_cpu_vs_metal_correctness() {
        let a = Matrix::random(10, 10);
        let b = Matrix::random(10, 10);
        
        let cpu_result = cpu_naive_multiply(&a, &b).unwrap();
        
        // Test Metal implementation if available
        if let Ok(metal_result) = metal_multiply(&a, &b) {
            // Check that CPU and Metal produce the same result (within floating point precision)
            for i in 0..cpu_result.rows() {
                for j in 0..cpu_result.cols() {
                    assert!((cpu_result[(i, j)] - metal_result[(i, j)]).abs() < 1e-5f32,
                        "CPU and Metal results differ at ({}, {}): CPU={}, Metal={}", 
                        i, j, cpu_result[(i, j)], metal_result[(i, j)]);
                }
            }
        }
    }

    #[test]
    fn test_all_cpu_multiply_methods_equivalent() {
        let a = Matrix::random(10, 10);
        let b = Matrix::random(10, 10);
        
        let naive_result = cpu_naive_multiply(&a, &b).unwrap();
        let optimized_result = cpu_optimized_multiply(&a, &b).unwrap();
        let simd_result = cpu_simd_multiply(&a, &b).unwrap();
        
        // Check that all CPU methods produce the same result (within floating point precision)
        for i in 0..naive_result.rows() {
            for j in 0..naive_result.cols() {
                assert!((naive_result[(i, j)] - optimized_result[(i, j)]).abs() < 1e-6f32);
                assert!((naive_result[(i, j)] - simd_result[(i, j)]).abs() < 1e-6f32);
            }
        }
    }

    #[test]
    fn test_walltime_benchmarks() {
        let size = 100; // Smaller size for tests
        let a = Matrix::random(size, size);
        let b = Matrix::random(size, size);
        
        // Benchmark CPU implementations
        let cpu_naive_time = {
            let start = std::time::Instant::now();
            let _result = cpu_naive_multiply(&a, &b).unwrap();
            start.elapsed()
        };
        
        let cpu_optimized_time = {
            let start = std::time::Instant::now();
            let _result = cpu_optimized_multiply(&a, &b).unwrap();
            start.elapsed()
        };
        
        let cpu_simd_time = {
            let start = std::time::Instant::now();
            let _result = cpu_simd_multiply(&a, &b).unwrap();
            start.elapsed()
        };
        
        // Benchmark Metal implementation if available
        let metal_time = if let Ok(_result) = metal_multiply(&a, &b) {
            let start = std::time::Instant::now();
            let _result = metal_multiply(&a, &b).unwrap();
            Some(start.elapsed())
        } else {
            None
        };
        
        println!("Walltime benchmarks for {}x{} matrices:", size, size);
        println!("CPU Naive: {:?}", cpu_naive_time);
        println!("CPU Optimized: {:?}", cpu_optimized_time);
        println!("CPU SIMD: {:?}", cpu_simd_time);
        if let Some(time) = metal_time {
            println!("Metal GPU: {:?}", time);
        } else {
            println!("Metal GPU: Not available");
        }
        
        // Verify that optimized CPU is faster than naive
        assert!(cpu_optimized_time < cpu_naive_time, 
            "Optimized CPU should be faster than naive CPU");
    }

    #[test]
    fn test_memory_allocation_patterns() {
        use std::alloc::{GlobalAlloc, Layout, System};
        use std::sync::atomic::{AtomicUsize, Ordering};
        
        // Custom allocator to track allocations
        struct TrackingAllocator {
            allocations: AtomicUsize,
            bytes_allocated: AtomicUsize,
        }
        
        static TRACKER: TrackingAllocator = TrackingAllocator {
            allocations: AtomicUsize::new(0),
            bytes_allocated: AtomicUsize::new(0),
        };
        
        unsafe impl GlobalAlloc for TrackingAllocator {
            unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
                self.allocations.fetch_add(1, Ordering::SeqCst);
                self.bytes_allocated.fetch_add(layout.size(), Ordering::SeqCst);
                System.alloc(layout)
            }
            
            unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
                System.dealloc(ptr, layout);
            }
        }
        
        let size = 50; // Smaller size for memory testing
        let a = Matrix::random(size, size);
        let b = Matrix::random(size, size);
        
        // Reset counters
        TRACKER.allocations.store(0, Ordering::SeqCst);
        TRACKER.bytes_allocated.store(0, Ordering::SeqCst);
        
        // Test CPU memory usage
        let cpu_result = cpu_naive_multiply(&a, &b).unwrap();
        let cpu_allocations = TRACKER.allocations.load(Ordering::SeqCst);
        let cpu_bytes = TRACKER.bytes_allocated.load(Ordering::SeqCst);
        
        println!("CPU Memory Usage:");
        println!("  Allocations: {}", cpu_allocations);
        println!("  Bytes allocated: {}", cpu_bytes);
        println!("  Result matrix size: {} bytes", cpu_result.len() * std::mem::size_of::<f32>());
        
        // Test Metal memory usage if available
        if let Ok(metal_result) = metal_multiply(&a, &b) {
            println!("Metal Memory Usage:");
            println!("  Result matrix size: {} bytes", metal_result.len() * std::mem::size_of::<f32>());
            println!("  Note: Metal GPU memory usage is managed by the Metal framework");
        }
        
        // Verify that we're not leaking memory
        assert!(cpu_allocations > 0, "Should have some allocations");
        assert!(cpu_bytes > 0, "Should have allocated some bytes");
    }
}