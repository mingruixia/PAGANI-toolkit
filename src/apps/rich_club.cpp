// RichClub dir_for_csr num_of_random_networks [k_max]
#include <algorithm>
#include <cmath>
#include <fstream>

#include "app_util.hpp"
#include "pagani/metrics.hpp"
#include "pagani/random_network.hpp"

using namespace pagani;

int main(int argc, char** argv) {
    return run_tool("RichClub", argc, argv, [](int argc, char** argv) {
        if (argc != 3 && argc != 4)
            throw UsageError("RichClub dir_for_csr num_of_random_networks [k_max]");
        const std::string dir = argv[1];
        const int nrand = parse_random_count(argv[2]);
        const auto requested = argc == 4 ? parse_int(argv[3], "k_max") : 0;
        if (argc == 4 && (requested < 1 || requested > std::numeric_limits<std::int32_t>::max()))
            throw UsageError("k_max must be a positive integer within the CSR node count range");

        for (const auto& name : csr_files(dir)) {
            const auto path = path_join(dir, name);
            const auto graph = load_network(path);
            check_symmetric(graph, path);
            auto max_level = static_cast<std::uint32_t>(requested);
            if (!requested)
                for (std::uint32_t u = 0; u < graph.n; ++u)
                    max_level = std::max(max_level, graph.degree(u));

            RichClub curve(graph, kWeighted, max_level);
            const auto observed = curve.coefficients(graph);
            std::vector<double> sums(max_level, 0.0);
            std::vector<int> valid_counts(max_level, 0);
            if (max_level && graph.nnz()) {
                for_each_random_network(graph, nrand, random_networks_seed(graph),
                    [&](int, const Csr& random) {
                        const auto values = curve.coefficients(random);
                        for (std::size_t k = 0; k < values.size(); ++k)
                            if (std::isfinite(values[k])) {
                                sums[k] += values[k];
                                ++valid_counts[k];
                            }
                    });
            }

            const auto output = path_without_extension(path) + "_richclub.txt";
            std::ofstream out(output);
            out << std::setprecision(std::numeric_limits<double>::max_digits10)
                << "# k phi mean_phi_rand phi_norm nodes\n";
            const double undefined = std::numeric_limits<double>::quiet_NaN();
            for (std::size_t k = 0; k < observed.size(); ++k) {
                const double mean = valid_counts[k] ? sums[k] / valid_counts[k] : undefined;
                const double normalized = mean > 0.0 ? observed[k] / mean : undefined;
                out << k + 1 << '\t' << observed[k] << '\t' << mean << '\t'
                    << normalized << '\t' << curve.club_sizes()[k] << '\n';
            }
            out.close();
            if (!out) throw Error("cannot write " + output);
        }
        return 0;
    });
}
