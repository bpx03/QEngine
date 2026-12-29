// The folder of Glimmer's drafter from every way to write the model's folder (src/models/glimmer/drafter_dir.h). No GPU.
#include <cstdio>
#include "../src/models/glimmer/drafter_dir.h"

int main() {
    namespace fs = std::filesystem;
    const fs::path here = fs::temp_directory_path() / "gl_drafter_dir" / "muse";
    fs::create_directories(here / "sub");
    fs::current_path(here);
    const std::string want = here.string() + "-assistant";
    int bad = 0;
    for (const std::string& m : {here.string(), here.string() + "/", here.string() + "//", std::string("."), std::string("./"), std::string("../muse"), std::string("../muse/"), std::string("sub/..")}) {
        const std::string got = gl::beside_model(m);
        if (got != want) printf("%s: %s, not %s\n", m.c_str(), got.c_str(), want.c_str()), bad++;
    }
    printf(bad ? "FAILED\n" : "glimmer_drafter_dir_unit: ok\n");
    return bad != 0;
}
