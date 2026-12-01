// Assortativity dir_for_csr
#include <fstream>

#include "app_util.hpp"
#include "pagani/metrics.hpp"

using namespace pagani;

int main(int argc, char** argv) {
    return run_tool("Assortativity", argc, argv, [](int argc, char** argv) {
        if (argc != 2) throw UsageError("Assortativity dir_for_csr");
        const std::string dir = argv[1];
        for (const auto& name : csr_files(dir)) {
            const auto path = path_join(dir, name);
            const auto graph = load_network(path);
            check_symmetric(graph, path);

            const auto output = path_without_extension(path) + "_assort.txt";
            std::ofstream out(output);
            out << std::setprecision(std::numeric_limits<double>::max_digits10)
                << assortativity(graph, kWeighted) << '\n';
            out.close();
            if (!out) throw Error("cannot write " + output);
        }
        return 0;
    });
}
