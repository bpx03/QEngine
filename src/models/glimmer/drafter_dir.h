// Where the drafter lies when nobody names a place: beside the model's folder, with its name and "-assistant". The path as the user typed it is no name:
// it may end in a slash or be "." (test: tests/glimmer_drafter_dir_unit.cpp).
#pragma once
#include <filesystem>
#include <string>

namespace gl {
inline std::string beside_model(const std::string& model) {
    std::filesystem::path p = std::filesystem::absolute(model).lexically_normal();
    if (!p.has_filename()) p = p.parent_path();
    return p.string() + "-assistant";
}
}  // namespace gl
