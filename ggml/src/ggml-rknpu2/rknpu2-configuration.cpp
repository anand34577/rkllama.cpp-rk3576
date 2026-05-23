#include <algorithm>
#include "ggml-impl.h"

#include "rknpu2-configuration.h"

#include <arm_neon.h>
#include <cstdlib>
#include <sstream>
#include <fstream>
#include <cstring>

namespace {
    // Function for parsing ENV variable
    std::vector<std::string> split_string(const std::string& str, char delimiter) {
        std::vector<std::string> tokens;
        std::string token;
        std::istringstream tokenStream(str);
        while (std::getline(tokenStream, token, delimiter)) {
            if(!token.empty()) tokens.push_back(token);
        }
        return tokens;
    }

    // Function for parsing complex integer lists
    std::vector<int> parse_int_list(const std::string& str) {
        std::vector<int> result;
        if (str.empty()) return result;
        std::stringstream ss(str);
        std::string token;
        while (std::getline(ss, token, ',')) {
            if (token.empty()) continue;
            auto dash_pos = token.find('-');
            if (dash_pos != std::string::npos) {
                int start = std::strtol(token.substr(0, dash_pos).c_str(), nullptr, 10);
                int end   = std::strtol(token.substr(dash_pos + 1).c_str(), nullptr, 10);
                for (int i = start; i <= end; ++i) result.push_back(i);
            } else {
                result.push_back(std::strtol(token.c_str(), nullptr, 10));
            }
        }
        std::sort(result.begin(), result.end());
        result.erase(std::unique(result.begin(), result.end()), result.end());
        return result;
    }

    // ---------------------------------------------------------------------------
    // Auto-detect the Rockchip SoC variant from the device-tree compatible string.
    // Returns "RK3588", "RK3576", or "" (unknown) so the caller can decide the
    // fallback.
    //
    // /proc/device-tree/compatible contains multiple NUL-separated strings, e.g.:
    //   "rockchip,rk3588-evb1-v10\0rockchip,rk3588\0"
    // We replace the NUL bytes with spaces and do a simple substring search.
    // ---------------------------------------------------------------------------
    std::string detect_soc_type() {
        // Primary path: device-tree compatible
        {
            std::ifstream f("/proc/device-tree/compatible", std::ios::binary);
            if (f.is_open()) {
                std::string content((std::istreambuf_iterator<char>(f)),
                                     std::istreambuf_iterator<char>());
                // Replace NUL separators so std::string::find works across entries
                for (char& c : content) {
                    if (c == '\0') c = ' ';
                }
                // Check most-specific variants first
                if (content.find("rk3588s") != std::string::npos) return "RK3588";
                if (content.find("rk3588")  != std::string::npos) return "RK3588";
                if (content.find("rk3576")  != std::string::npos) return "RK3576";
                if (content.find("rk3566")  != std::string::npos) return "RK3566";
                if (content.find("rk3568")  != std::string::npos) return "RK3568";
            }
        }

        // Fallback: /proc/cpuinfo Hardware field
        {
            std::ifstream f("/proc/cpuinfo");
            if (f.is_open()) {
                std::string line;
                while (std::getline(f, line)) {
                    // Lower-case comparison
                    std::string lower = line;
                    std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
                    if (lower.find("hardware") != std::string::npos) {
                        if (lower.find("rk3588") != std::string::npos) return "RK3588";
                        if (lower.find("rk3576") != std::string::npos) return "RK3576";
                        if (lower.find("rk3566") != std::string::npos) return "RK3566";
                        if (lower.find("rk3568") != std::string::npos) return "RK3568";
                    }
                }
            }
        }

        return ""; // unknown
    }
} // anonymous namespace

namespace rknpu2_configuration {

Rknpu2ConfigManager& Rknpu2ConfigManager::get_instance() {
    static Rknpu2ConfigManager instance;
    return instance;
}

const std::vector<std::string>* Rknpu2DeviceConfig::get_active_pattern(int tensor_type) const {
    auto it = default_patterns.find(tensor_type);
    if (it == default_patterns.end()) {
        return nullptr;
    }

    if (use_custom_pattern && !custom_hybrid_pattern.empty()) {
        return &custom_hybrid_pattern;
    }

    return &it->second;
}

const Rknpu2HardwarePipeline* Rknpu2DeviceConfig::resolve_op_support(const struct ggml_tensor* w_tensor) const {
    if (!w_tensor) return nullptr;

    auto find_pipeline = [this](const std::string& name) -> const Rknpu2HardwarePipeline* {
        for (const auto& pipe : hardware_pipelines) {
            if (pipe.pipeline_name == name) return &pipe;
        }
        return nullptr;
    };

    // Retrieve active quantization pattern based on tensor type (or custom ENV variable)
    const std::vector<std::string>* pattern_ptr = get_active_pattern((int)w_tensor->type);

    // If no pattern is registered for this type → reject so CPU backend handles it
    if (!pattern_ptr || pattern_ptr->empty()) {
        return nullptr;
    }

    const auto& pattern = *pattern_ptr;

    // Acquiring the lock on the pattern mutex for thread-safe tensor tracking
    std::lock_guard<std::mutex> lock(*pattern_mutex);

    // Retrieving the unique tensor name
    std::string name = w_tensor->name;
    if (name.empty()) {
        name = "ptr_" + std::to_string(reinterpret_cast<uintptr_t>(w_tensor));
    }

    // Assigning the next sequence number if this tensor is seen for the first time
    if (tensor_sequence_map.find(name) == tensor_sequence_map.end()) {
        tensor_sequence_map[name] = global_tensor_counter++;
    }

    // Selecting the pipeline cyclically based on the defined pattern
    int seq_id = tensor_sequence_map[name];
    size_t pattern_idx = seq_id % pattern.size();

    const std::string& selected_pipeline = pattern[pattern_idx];
    const auto* pipeline = find_pipeline(selected_pipeline);

    // If no hardware pipeline exists with this name → reject (CPU fallback)
    if (!pipeline) {
        return nullptr;
    }

    return pipeline;
}

Rknpu2ConfigManager::Rknpu2ConfigManager() {
    // Reading custom hybrid pattern ENV variable
    const char* env_pattern = std::getenv("RKNPU_HYBRID");
    bool use_custom_pattern = false;
    std::vector<std::string> custom_pattern;

    if (env_pattern != nullptr) {
        custom_pattern = split_string(env_pattern, ',');
        use_custom_pattern = true;
    }

    // Reading specific active cores ENV variable
    const char* env_cores = std::getenv("RKNPU_CORES");
    std::vector<int> custom_cores;
    if (env_cores != nullptr) {
        custom_cores = parse_int_list(env_cores);
    }

    // Reading target device ENV variable
    const char* env_device = std::getenv("RKNPU_DEVICE");
    std::string requested_device = env_device ? std::string(env_device) : "";

    // =========================================================================
    // --- Define RK3588 Configuration (3-core NPU) ---
    // Supports: F16, Q8_0, Q6_K, Q4_K, Q4_0 on NPU
    // =========================================================================
    Rknpu2DeviceConfig rk3588_config;
    rk3588_config.device_name = "RK3588";
    rk3588_config.active_cores = custom_cores.empty() ? std::vector<int>{0, 1, 2} : custom_cores;
    rk3588_config.max_k_limit  = 8192;
    rk3588_config.hardware_pipelines = std::vector<Rknpu2HardwarePipeline>{
        {
            /* .pipeline_name = */ "W16A16_STANDARD",
            /* .npu_type_a    = */ NPU_TYPE_FP16,
            /* .npu_type_b    = */ NPU_TYPE_FP16,
            /* .npu_type_c    = */ NPU_TYPE_FP32,
            /* .mm_type       = */ RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT32,
            /* .k_align       = */ 32,
            /* .n_align       = */ 16,
            /* .effective_k   = */ 0,
            /* .use_hadamard  = */ false
        },
        {
            /* .pipeline_name = */ "W16A16_HADAMARD",
            /* .npu_type_a    = */ NPU_TYPE_FP16,
            /* .npu_type_b    = */ NPU_TYPE_FP16,
            /* .npu_type_c    = */ NPU_TYPE_FP32,
            /* .mm_type       = */ RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT32,
            /* .k_align       = */ 32,
            /* .n_align       = */ 16,
            /* .effective_k   = */ 0,
            /* .use_hadamard  = */ true
        },
        {
            /* .pipeline_name = */ "W8A8_STANDARD",
            /* .npu_type_a    = */ NPU_TYPE_INT8,
            /* .npu_type_b    = */ NPU_TYPE_INT8,
            /* .npu_type_c    = */ NPU_TYPE_INT32,
            /* .mm_type       = */ RKNN_INT8_MM_INT8_TO_INT32,
            /* .k_align       = */ 32,
            /* .n_align       = */ 32,
            /* .effective_k   = */ 0,
            /* .use_hadamard  = */ false
        },
        {
            /* .pipeline_name = */ "W8A8_HADAMARD",
            /* .npu_type_a    = */ NPU_TYPE_INT8,
            /* .npu_type_b    = */ NPU_TYPE_INT8,
            /* .npu_type_c    = */ NPU_TYPE_INT32,
            /* .mm_type       = */ RKNN_INT8_MM_INT8_TO_INT32,
            /* .k_align       = */ 32,
            /* .n_align       = */ 32,
            /* .effective_k   = */ 0,
            /* .use_hadamard  = */ true
        },
        {
            /* .pipeline_name = */ "W4A4_STANDARD",
            /* .npu_type_a    = */ NPU_TYPE_INT4,
            /* .npu_type_b    = */ NPU_TYPE_INT4,
            /* .npu_type_c    = */ NPU_TYPE_INT16,
            /* .mm_type       = */ RKNN_INT4_MM_INT4_TO_INT16,
            /* .k_align       = */ 32,
            /* .n_align       = */ 64,
            /* .effective_k   = */ 0,
            /* .use_hadamard  = */ false
        },
        {
            /* .pipeline_name = */ "W4A4_HADAMARD",
            /* .npu_type_a    = */ NPU_TYPE_INT4,
            /* .npu_type_b    = */ NPU_TYPE_INT4,
            /* .npu_type_c    = */ NPU_TYPE_INT16,
            /* .mm_type       = */ RKNN_INT4_MM_INT4_TO_INT16,
            /* .k_align       = */ 32,
            /* .n_align       = */ 64,
            /* .effective_k   = */ 0,
            /* .use_hadamard  = */ true
        }
    };

    rk3588_config.use_custom_pattern    = use_custom_pattern;
    rk3588_config.custom_hybrid_pattern = custom_pattern;

    // NPU-eligible types on RK3588
    rk3588_config.default_patterns[(int)GGML_TYPE_F16]  = {"W16A16_STANDARD"};
    rk3588_config.default_patterns[(int)GGML_TYPE_Q8_0] = {"W8A8_STANDARD"};
    rk3588_config.default_patterns[(int)GGML_TYPE_Q6_K] = {"W8A8_STANDARD", "W4A4_HADAMARD"};
    rk3588_config.default_patterns[(int)GGML_TYPE_Q5_K] = {"W8A8_STANDARD"};
    rk3588_config.default_patterns[(int)GGML_TYPE_Q5_0] = {"W8A8_STANDARD"};
    rk3588_config.default_patterns[(int)GGML_TYPE_Q4_K] = {"W4A4_HADAMARD"};
    rk3588_config.default_patterns[(int)GGML_TYPE_Q4_0] = {"W4A4_HADAMARD"};

    device_configs["RK3588"] = rk3588_config;

    // =========================================================================
    // --- Define RK3576 Configuration (2-core NPU) ---
    //
    // Hardware constraints on RK3576:
    //   - Only 2 NPU cores (0 and 1). Core 2 does NOT exist → never use it.
    //   - INT4 MatMul (W4A4) is NOT supported by the NPU hardware on RK3576.
    //   - Only F16 and Q8_0 (W16A16, W8A8) run correctly on the NPU.
    //   - Q4_0, Q4_K, Q5_0, Q5_K, Q6_K → NOT mapped → CPU backend handles them.
    //   - max_k_limit is halved compared to RK3588.
    // =========================================================================
    Rknpu2DeviceConfig rk3576_config;
    rk3576_config.device_name = "RK3576";
    rk3576_config.active_cores = custom_cores.empty() ? std::vector<int>{0, 1} : custom_cores;
    rk3576_config.max_k_limit  = 4096;
    rk3576_config.hardware_pipelines = std::vector<Rknpu2HardwarePipeline>{
        // FP16 × FP16 → FP32  (works on RK3576)
        {
            /* .pipeline_name = */ "W16A16_STANDARD",
            /* .npu_type_a    = */ NPU_TYPE_FP16,
            /* .npu_type_b    = */ NPU_TYPE_FP16,
            /* .npu_type_c    = */ NPU_TYPE_FP32,
            /* .mm_type       = */ RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT32,
            /* .k_align       = */ 32,
            /* .n_align       = */ 16,
            /* .effective_k   = */ 0,
            /* .use_hadamard  = */ false
        },
        {
            /* .pipeline_name = */ "W16A16_HADAMARD",
            /* .npu_type_a    = */ NPU_TYPE_FP16,
            /* .npu_type_b    = */ NPU_TYPE_FP16,
            /* .npu_type_c    = */ NPU_TYPE_FP32,
            /* .mm_type       = */ RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT32,
            /* .k_align       = */ 32,
            /* .n_align       = */ 16,
            /* .effective_k   = */ 0,
            /* .use_hadamard  = */ true
        },
        // INT8 × INT8 → INT32  (works on RK3576)
        {
            /* .pipeline_name = */ "W8A8_STANDARD",
            /* .npu_type_a    = */ NPU_TYPE_INT8,
            /* .npu_type_b    = */ NPU_TYPE_INT8,
            /* .npu_type_c    = */ NPU_TYPE_INT32,
            /* .mm_type       = */ RKNN_INT8_MM_INT8_TO_INT32,
            /* .k_align       = */ 32,
            /* .n_align       = */ 32,
            /* .effective_k   = */ 0,
            /* .use_hadamard  = */ false
        },
        {
            /* .pipeline_name = */ "W8A8_HADAMARD",
            /* .npu_type_a    = */ NPU_TYPE_INT8,
            /* .npu_type_b    = */ NPU_TYPE_INT8,
            /* .npu_type_c    = */ NPU_TYPE_INT32,
            /* .mm_type       = */ RKNN_INT8_MM_INT8_TO_INT32,
            /* .k_align       = */ 32,
            /* .n_align       = */ 32,
            /* .effective_k   = */ 0,
            /* .use_hadamard  = */ true
        }
        // NOTE: W4A4_STANDARD / W4A4_HADAMARD intentionally omitted.
        // INT4 MatMul is NOT supported on RK3576 hardware.
        // Tensors of type Q4_x, Q5_x, Q6_K have NO entry in default_patterns
        // below, so resolve_op_support() returns nullptr → CPU backend takes over.
    };

    rk3576_config.use_custom_pattern    = use_custom_pattern;
    rk3576_config.custom_hybrid_pattern = custom_pattern;

    // Only F16 and Q8_0 go to the RK3576 NPU.
    // All other quant types (Q4_0, Q4_K, Q5_0, Q5_K, Q6_K, Q3_K, Q2_K …)
    // are deliberately NOT listed → resolve_op_support() returns nullptr
    // → ggml_backend_rknpu_device_supports_op() returns false
    // → the CPU backend handles those ops transparently.
    rk3576_config.default_patterns[(int)GGML_TYPE_F16]  = {"W16A16_STANDARD"};
    rk3576_config.default_patterns[(int)GGML_TYPE_Q8_0] = {"W8A8_STANDARD"};
    // Everything else: intentionally left unmapped → CPU fallback

    device_configs["RK3576"] = rk3576_config;

    // =========================================================================
    // Device selection priority:
    //   1. RKNPU_DEVICE environment variable (explicit override)
    //   2. Auto-detected SoC type from /proc/device-tree/compatible
    //   3. First device in the map (last-resort fallback, logs a warning)
    // =========================================================================
    if (!requested_device.empty()) {
        if (device_configs.count(requested_device)) {
            select_device(requested_device);
            fprintf(stderr, "rknpu2: device selected via RKNPU_DEVICE env: %s\n",
                    requested_device.c_str());
        } else {
            fprintf(stderr, "rknpu2: WARNING: RKNPU_DEVICE='%s' is not a known device. "
                    "Falling back to auto-detection.\n", requested_device.c_str());
            requested_device.clear();
        }
    }

    if (requested_device.empty()) {
        std::string detected = detect_soc_type();
        if (!detected.empty() && device_configs.count(detected)) {
            select_device(detected);
            fprintf(stderr, "rknpu2: auto-detected SoC: %s\n", detected.c_str());
        } else {
            // Could not detect → pick RK3588 as the safe default and warn loudly
            const std::string fallback = "RK3588";
            select_device(fallback);
            fprintf(stderr,
                "rknpu2: WARNING: SoC auto-detection failed (detected='%s').\n"
                "rknpu2: Defaulting to %s configuration.\n"
                "rknpu2: If you are on a different platform, set RKNPU_DEVICE explicitly\n"
                "rknpu2: (e.g. export RKNPU_DEVICE=RK3576) to avoid NPU core errors.\n",
                detected.c_str(), fallback.c_str());
        }
    }
}

bool Rknpu2ConfigManager::select_device(const std::string& device_name) {
    auto it = device_configs.find(device_name);
    if (it != device_configs.end()) {
        current_config = &it->second;
        return true;
    }
    return false;
}

const Rknpu2DeviceConfig& Rknpu2ConfigManager::get_current_config() const {
    GGML_ASSERT(current_config != nullptr && "No device configuration selected or available.");
    return *current_config;
}

} // namespace rknpu2_configuration
