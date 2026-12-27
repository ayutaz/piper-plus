// PIPER_PLUS_DEFAULT_MODEL / PIPER_PLUS_DEFAULT_CONFIG in the C++ CLI.
//
// parseArgs() in src/cpp/main.cpp reads these two environment variables
// before the argument loop, so they supply the model / config path when
// --model / --config is omitted, and an explicit flag still wins. Nothing
// tested that.
//
// main.cpp is the CLI translation unit with a main() of its own, so this test
// does not reproduce parseArgs(): it starts the real piper-plus binary (the
// build passes its path in PIPER_PLUS_CLI_PATH) and reads what the CLI says.
// No real model is needed:
//
//   - a model path that does not exist stops parseArgs() with
//     "piper-plus: model: missing (<path>)", which names the path the CLI took;
//   - with an existing (dummy) model file, --debug logs
//     "Model path: <path>" and "Model config path: <path>" right after
//     parseArgs() returns, before the model is loaded. The load then fails on
//     the dummy bytes, which does not matter here.

#include <gtest/gtest.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#define popen _popen
#define pclose _pclose
#else
#include <sys/wait.h>
#include <unistd.h>
#endif

#ifndef PIPER_PLUS_CLI_PATH
#error "PIPER_PLUS_CLI_PATH must point at the piper-plus CLI binary"
#endif

namespace {

namespace fs = std::filesystem;

constexpr const char* kDefaultModelEnv = "PIPER_PLUS_DEFAULT_MODEL";
constexpr const char* kDefaultConfigEnv = "PIPER_PLUS_DEFAULT_CONFIG";
constexpr const char* kModelDirEnv = "PIPER_PLUS_MODEL_DIR";

void setEnv(const char* name, const std::string& value) {
#ifdef _WIN32
    _putenv_s(name, value.c_str());
#else
    setenv(name, value.c_str(), 1);
#endif
}

void unsetEnv(const char* name) {
#ifdef _WIN32
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

std::string quote(const std::string& s) {
#ifdef _WIN32
    return "\"" + s + "\"";
#else
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') {
            out += "'\\''";
        } else {
            out += c;
        }
    }
    return out + "'";
#endif
}

struct CliResult {
    int status;          // non-zero when the CLI failed
    std::string output;  // stdout and stderr together
};

// Runs the CLI with `args`, stdin closed, and returns its exit status and
// combined output. The environment is inherited from this process.
CliResult runCli(const std::vector<std::string>& args) {
    std::string command = quote(PIPER_PLUS_CLI_PATH);
    for (const auto& arg : args) {
        command += " " + quote(arg);
    }
#ifdef _WIN32
    command += " < NUL 2>&1";
    // cmd /c strips the outer pair of quotes when the line starts with one.
    command = "\"" + command + "\"";
#else
    command += " < /dev/null 2>&1";
#endif

    CliResult result{0, ""};
    FILE* pipe = popen(command.c_str(), "r");
    if (pipe == nullptr) {
        ADD_FAILURE() << "popen failed for: " << command;
        result.status = -1;
        return result;
    }
    char buffer[4096];
    size_t n;
    while ((n = fread(buffer, 1, sizeof(buffer), pipe)) > 0) {
        result.output.append(buffer, n);
    }
    result.status = pclose(pipe);
    return result;
}

// Per-test temp directory plus a clean copy of the three env vars the CLI
// reads for model paths; restores them on destruction.
class Sandbox {
   public:
    Sandbox() {
        static std::atomic<int> counter{0};
#ifdef _WIN32
        const auto pid = _getpid();
#else
        const auto pid = getpid();
#endif
        dir_ = fs::temp_directory_path() /
               ("piper_default_model_env_" + std::to_string(pid) + "_" + std::to_string(counter++));
        fs::remove_all(dir_);
        fs::create_directories(dir_ / "models");

        for (const char* name : {kDefaultModelEnv, kDefaultConfigEnv, kModelDirEnv}) {
            const char* value = std::getenv(name);
            saved_.push_back(value ? std::optional<std::string>(value) : std::nullopt);
            unsetEnv(name);
        }
        // Keep the model-name fallback away from the user's model directory.
        setEnv(kModelDirEnv, (dir_ / "models").string());
    }

    ~Sandbox() {
        const char* names[] = {kDefaultModelEnv, kDefaultConfigEnv, kModelDirEnv};
        for (size_t i = 0; i < saved_.size(); ++i) {
            if (saved_[i]) {
                setEnv(names[i], *saved_[i]);
            } else {
                unsetEnv(names[i]);
            }
        }
        std::error_code ec;
        fs::remove_all(dir_, ec);
    }

    std::string writeFile(const std::string& name, const std::string& body) {
        const fs::path path = dir_ / name;
        std::ofstream(path, std::ios::binary) << body;
        return path.string();
    }

    std::string missing(const std::string& name) const { return (dir_ / name).string(); }

   private:
    fs::path dir_;
    std::vector<std::optional<std::string>> saved_;
};

TEST(DefaultModelEnvCli, DefaultModelEnvSuppliesOmittedModelFlag) {
    Sandbox sb;
    const std::string envModel = sb.missing("env-model.onnx");
    setEnv("PIPER_PLUS_DEFAULT_MODEL", envModel);

    const auto result = runCli({});

    EXPECT_NE(result.status, 0) << result.output;
    EXPECT_NE(result.output.find("piper-plus: model: missing (" + envModel + ")"),
              std::string::npos)
        << "without --model the CLI must take PIPER_PLUS_DEFAULT_MODEL; output:\n"
        << result.output;
}

TEST(DefaultModelEnvCli, ModelFlagWinsOverDefaultModelEnv) {
    Sandbox sb;
    const std::string envModel = sb.missing("env-model.onnx");
    const std::string flagModel = sb.missing("flag-model.onnx");
    setEnv("PIPER_PLUS_DEFAULT_MODEL", envModel);

    const auto result = runCli({"--model", flagModel});

    EXPECT_NE(result.status, 0) << result.output;
    EXPECT_NE(result.output.find("piper-plus: model: missing (" + flagModel + ")"),
              std::string::npos)
        << result.output;
    EXPECT_EQ(result.output.find(envModel), std::string::npos)
        << "--model must win over PIPER_PLUS_DEFAULT_MODEL; output:\n"
        << result.output;
}

TEST(DefaultModelEnvCli, DefaultConfigEnvSuppliesOmittedConfigFlag) {
    Sandbox sb;
    const std::string model = sb.writeFile("model.onnx", "not an onnx model");
    // The sibling config the CLI would pick when no config is given.
    sb.writeFile("model.onnx.json", "{}");
    const std::string envConfig = sb.writeFile("env-config.json", "{}");
    setEnv("PIPER_PLUS_DEFAULT_MODEL", model);
    setEnv("PIPER_PLUS_DEFAULT_CONFIG", envConfig);

    const auto result = runCli({"--debug"});

    // The dummy model cannot load: the CLI must report that and exit
    // non-zero instead of terminating on an uncaught exception. The config
    // "{}" itself loads (cli-flag-contract.toml [language_resolution]
    // config_counts: no num_speakers is no error), so the line is the
    // model's own.
    EXPECT_NE(result.status, 0) << result.output;
    EXPECT_NE(result.output.find("piper-plus: model: invalid-onnx (" + model), std::string::npos)
        << result.output;
    EXPECT_NE(result.output.find("Model path: " + model), std::string::npos)
        << "without --model the CLI must take PIPER_PLUS_DEFAULT_MODEL; output:\n"
        << result.output;
    EXPECT_NE(result.output.find("Model config path: " + envConfig), std::string::npos)
        << "without --config the CLI must take PIPER_PLUS_DEFAULT_CONFIG, not the "
           "sibling model.onnx.json; output:\n"
        << result.output;
}

TEST(DefaultModelEnvCli, ConfigFlagWinsOverDefaultConfigEnv) {
    Sandbox sb;
    const std::string model = sb.writeFile("model.onnx", "not an onnx model");
    const std::string envConfig = sb.writeFile("env-config.json", "{}");
    const std::string flagConfig = sb.writeFile("flag-config.json", "{}");
    setEnv("PIPER_PLUS_DEFAULT_CONFIG", envConfig);

    const auto result = runCli({"--model", model, "--config", flagConfig, "--debug"});

    EXPECT_NE(result.output.find("Model config path: " + flagConfig), std::string::npos)
        << result.output;
    EXPECT_EQ(result.output.find("Model config path: " + envConfig), std::string::npos)
        << "--config must win over PIPER_PLUS_DEFAULT_CONFIG; output:\n"
        << result.output;
}

TEST(DefaultModelEnvCli, WithoutDefaultConfigEnvSiblingConfigIsUsed) {
    Sandbox sb;
    // Control for DefaultConfigEnvSuppliesOmittedConfigFlag: the same files
    // without the env var resolve to the sibling config, so the log line does
    // tell the two sources apart.
    const std::string model = sb.writeFile("model.onnx", "not an onnx model");
    const std::string sibling = sb.writeFile("model.onnx.json", "{}");

    const auto result = runCli({"--model", model, "--debug"});

    EXPECT_NE(result.output.find("Model config path: " + sibling), std::string::npos)
        << result.output;
}

}  // namespace
