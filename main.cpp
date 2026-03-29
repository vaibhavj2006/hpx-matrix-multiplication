#include <hpx/algorithm.hpp>
#include <hpx/future.hpp>
#include <hpx/init.hpp>
#include <hpx/modules/timing.hpp>
#include <hpx/program_options.hpp>

#include <iostream>
#include <vector>
#include <algorithm>

// Print matrix (only if small)
void print_matrix(const std::vector<int>& M, std::size_t m, std::size_t n)
{
    if (m > 10 || n > 10) return;

    std::cout << "Result Matrix:\n";
    for (std::size_t i = 0; i < m; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            std::cout << M[i * n + j] << " ";
        }
        std::cout << "\n";
    }
}

int hpx_main(hpx::program_options::variables_map& vm)
{
    std::size_t const m1 = vm["n"].as<std::size_t>();
    std::size_t const n1 = vm["m"].as<std::size_t>();
    std::size_t const m2 = n1;
    std::size_t const n2 = vm["k"].as<std::size_t>();

    std::vector<int> A(m1 * n1);
    std::vector<int> B(m2 * n2);
    std::vector<int> R(m1 * n2, 0);

    // Initialize matrices in parallel
    hpx::experimental::for_loop(hpx::execution::par, std::size_t(0), m1 * n1,
        [&](std::size_t i) {
            A[i] = i % 100;
        });

    hpx::experimental::for_loop(hpx::execution::par, std::size_t(0), m2 * n2,
        [&](std::size_t i) {
            B[i] = (i + 1) % 100;
        });

    hpx::chrono::high_resolution_timer timer;

    const std::size_t TILE_SIZE = 64;

    std::size_t num_i_blocks = (m1 + TILE_SIZE - 1) / TILE_SIZE;
    std::size_t num_j_blocks = (n2 + TILE_SIZE - 1) / TILE_SIZE;

    // 2D parallel tiled multiplication
    hpx::experimental::for_loop(
        hpx::execution::par,
        std::size_t(0), num_i_blocks * num_j_blocks,
        [&](std::size_t idx)
    {
        std::size_t i_block = idx / num_j_blocks;
        std::size_t j_block = idx % num_j_blocks;

        std::size_t is = i_block * TILE_SIZE;
        std::size_t ie = std::min(is + TILE_SIZE, m1);

        std::size_t js = j_block * TILE_SIZE;
        std::size_t je = std::min(js + TILE_SIZE, n2);

        for (std::size_t ks = 0; ks < n1; ks += TILE_SIZE)
        {
            std::size_t ke = std::min(ks + TILE_SIZE, n1);

            for (std::size_t i = is; i < ie; ++i)
            {
                int* Ri = &R[i * n2];

                for (std::size_t k = ks; k < ke; ++k)
                {
                    int A_ik = A[i * n1 + k];
                    const int* Bk = &B[k * n2];

                    for (std::size_t j = js; j < je; ++j)
                    {
                        Ri[j] += A_ik * Bk[j];
                    }
                }
            }
        }
    });

    double elapsed = timer.elapsed();

    print_matrix(R, m1, n2);
    std::cout << "Time elapsed: " << elapsed << " seconds\n";

    return hpx::local::finalize();
}

int main(int argc, char* argv[])
{
    using namespace hpx::program_options;

    options_description cmdline("Usage: hpx_matrix_mul [options]");
    cmdline.add_options()
        ("n", value<std::size_t>()->default_value(1000), "Rows of first matrix")
        ("m", value<std::size_t>()->default_value(1000), "Cols of first / Rows of second")
        ("k", value<std::size_t>()->default_value(1000), "Cols of second matrix");

    hpx::local::init_params init_args;
    init_args.desc_cmdline = cmdline;

    return hpx::local::init(hpx_main, argc, argv, init_args);
}