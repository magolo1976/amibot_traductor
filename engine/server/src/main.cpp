#include "llm_comms.h"
#include "stt_whisper.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <winsock2.h>
    #include <ws2tcpip.h>
    #include <windows.h>
    #include <objbase.h>
    #include <mmdeviceapi.h>
    #include <audioclient.h>
    #include <ksmedia.h>
    typedef SOCKET socket_t;
    #define INVALID_SOCK INVALID_SOCKET
    #define CLOSE_SOCK(s) closesocket(s)
#else
    #include <arpa/inet.h>
    #include <netinet/in.h>
    #include <netinet/tcp.h>
    #include <sys/socket.h>
    #include <unistd.h>
    typedef int socket_t;
    #define INVALID_SOCK (-1)
    #define CLOSE_SOCK(s) close(s)
#endif

namespace fs = std::filesystem;

namespace {

// ============================================================================
// Utilidades de cadenas y JSON
// ============================================================================

std::string to_lower(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

std::string trim_copy(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

std::string json_escape(const std::string& input) {
    std::string out;
    out.reserve(input.size() + 16);
    for (unsigned char c : input) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
                break;
        }
    }
    return out;
}

struct JsonValue {
    enum Type { Null, Bool, Number, String, Array, Object };
    Type type = Null;
    bool bool_val = false;
    double num_val = 0.0;
    std::string str_val;
    std::vector<JsonValue> arr_val;
    std::map<std::string, JsonValue> obj_val;

    const JsonValue* get(const std::string& key) const {
        if (type != Object) return nullptr;
        auto it = obj_val.find(key);
        return (it != obj_val.end()) ? &it->second : nullptr;
    }

    std::string get_string(const std::string& key, const std::string& def = "") const {
        const JsonValue* v = get(key);
        return (v && v->type == String) ? v->str_val : def;
    }

    bool get_bool(const std::string& key, bool def = false) const {
        const JsonValue* v = get(key);
        return (v && v->type == Bool) ? v->bool_val : def;
    }

    double get_number(const std::string& key, double def = 0.0) const {
        const JsonValue* v = get(key);
        return (v && v->type == Number) ? v->num_val : def;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& src) : s_(src), pos_(0) {}

    bool parse(JsonValue& out) {
        skip_ws();
        if (!parse_value(out)) return false;
        skip_ws();
        return pos_ == s_.size();
    }

private:
    const std::string& s_;
    size_t pos_;

    void skip_ws() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) {
            ++pos_;
        }
    }

    static void append_codepoint_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0x10FFFF) {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    bool parse_hex4(uint32_t& val) {
        if (pos_ + 4 > s_.size()) return false;
        val = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s_[pos_++];
            val <<= 4;
            if (c >= '0' && c <= '9') val |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') val |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') val |= static_cast<uint32_t>(c - 'A' + 10);
            else return false;
        }
        return true;
    }

    bool parse_string(std::string& out) {
        if (pos_ >= s_.size() || s_[pos_] != '"') return false;
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return true;
            if (static_cast<unsigned char>(c) < 0x20) return false;
            if (c == '\\') {
                if (pos_ >= s_.size()) return false;
                char esc = s_[pos_++];
                switch (esc) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            if (pos_ + 2 <= s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                                pos_ += 2;
                                uint32_t low = 0;
                                if (!parse_hex4(low)) return false;
                                if (low >= 0xDC00 && low <= 0xDFFF) {
                                    cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                                }
                            }
                        }
                        append_codepoint_utf8(out, cp);
                        break;
                    }
                    default:
                        return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_number(double& out) {
        size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) return false;
        if (s_[pos_] == '0') {
            ++pos_;
        } else {
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ < s_.size() && s_[pos_] == '.') {
            ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) return false;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) return false;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        try {
            out = std::stod(s_.substr(start, pos_ - start));
            return true;
        } catch (...) {
            return false;
        }
    }

    bool parse_value(JsonValue& out) {
        skip_ws();
        if (pos_ >= s_.size()) return false;
        char c = s_[pos_];
        if (c == '"') {
            out = JsonValue{};
            out.type = JsonValue::String;
            return parse_string(out.str_val);
        }
        if (c == '{') {
            out = JsonValue{};
            out.type = JsonValue::Object;
            ++pos_;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
            while (true) {
                skip_ws();
                std::string key;
                if (!parse_string(key)) return false;
                skip_ws();
                if (pos_ >= s_.size() || s_[pos_] != ':') return false;
                ++pos_;
                JsonValue val;
                if (!parse_value(val)) return false;
                out.obj_val[std::move(key)] = std::move(val);
                skip_ws();
                if (pos_ >= s_.size()) return false;
                if (s_[pos_] == '}') { ++pos_; return true; }
                if (s_[pos_] != ',') return false;
                ++pos_;
            }
        }
        if (c == '[') {
            out = JsonValue{};
            out.type = JsonValue::Array;
            ++pos_;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
            while (true) {
                JsonValue val;
                if (!parse_value(val)) return false;
                out.arr_val.push_back(std::move(val));
                skip_ws();
                if (pos_ >= s_.size()) return false;
                if (s_[pos_] == ']') { ++pos_; return true; }
                if (s_[pos_] != ',') return false;
                ++pos_;
            }
        }
        if (s_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
            out = JsonValue{};
            out.type = JsonValue::Bool;
            out.bool_val = true;
            return true;
        }
        if (s_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
            out = JsonValue{};
            out.type = JsonValue::Bool;
            out.bool_val = false;
            return true;
        }
        if (s_.compare(pos_, 4, "null") == 0) {
            pos_ += 4;
            out = JsonValue{};
            out.type = JsonValue::Null;
            return true;
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            out = JsonValue{};
            out.type = JsonValue::Number;
            return parse_number(out.num_val);
        }
        return false;
    }
};

// ============================================================================
// Estado del motor y carga asíncrona del modelo
// ============================================================================

enum class EngineState {
    Loading = 0,
    Ready = 1,
    Failed = 2
};

struct ServerContext {
    llm_comms::LLMClient client;
    std::mutex infer_mutex;
    std::atomic<EngineState> state{ EngineState::Loading };
    std::string model_path;
    std::string model_alias = "translategemma-4b";
    std::string load_error;
    int n_ctx = 4096;
    int n_threads = 0;
    int n_gpu_layers = 0;

    stt_whisper_handle stt = nullptr;
    std::mutex stt_mutex;
    std::atomic<bool> stt_ready{ false };
    std::string stt_model_path;
    std::atomic<uint64_t> active_pc_session{ 0 };
};

std::string get_executable_dir() {
#ifdef _WIN32
    char buf[MAX_PATH];
    DWORD len = GetModuleFileNameA(nullptr, buf, MAX_PATH);
    if (len > 0 && len < MAX_PATH) {
        return fs::path(std::string(buf, len)).parent_path().string();
    }
#endif
    return fs::current_path().string();
}

std::string auto_discover_model() {
    std::vector<fs::path> roots = {
        fs::current_path() / "modelos",
        fs::path(get_executable_dir()) / "modelos",
        fs::path(get_executable_dir()) / ".." / ".." / "modelos"
    };
    for (const auto& root : roots) {
        std::error_code ec;
        if (!fs::exists(root, ec) || !fs::is_directory(root, ec)) continue;
        std::vector<std::string> found;
        for (const auto& entry : fs::recursive_directory_iterator(root, ec)) {
            if (entry.is_regular_file(ec) && to_lower(entry.path().extension().string()) == ".gguf") {
                found.push_back(fs::absolute(entry.path()).string());
            }
        }
        if (!found.empty()) {
            std::sort(found.begin(), found.end());
            for (const auto& p : found) {
                if (to_lower(p).find("translategemma") != std::string::npos) return p;
            }
            return found.front();
        }
    }
    return "";
}

std::string auto_discover_stt_model() {
    std::vector<fs::path> roots = {
        fs::current_path() / "modelos",
        fs::path(get_executable_dir()) / "modelos",
        fs::path(get_executable_dir()) / ".." / ".." / "modelos"
    };
    for (const auto& root : roots) {
        std::error_code ec;
        if (!fs::exists(root, ec) || !fs::is_directory(root, ec)) continue;
        std::vector<std::string> found;
        for (const auto& entry : fs::recursive_directory_iterator(root, ec)) {
            if (entry.is_regular_file(ec) && to_lower(entry.path().extension().string()) == ".bin") {
                found.push_back(fs::absolute(entry.path()).string());
            }
        }
        if (!found.empty()) {
            std::sort(found.begin(), found.end());
            for (const auto& p : found) {
                if (to_lower(p).find("ggml-base") != std::string::npos) return p;
            }
            for (const auto& p : found) {
                if (to_lower(p).find("ggml-") != std::string::npos) return p;
            }
            return found.front();
        }
    }
    return "";
}

std::string find_translator_html() {
    std::vector<fs::path> candidates = {
        fs::current_path() / "local_translator.html",
        fs::path(get_executable_dir()) / "local_translator.html",
        fs::path(get_executable_dir()) / ".." / ".." / "local_translator.html"
    };
    for (const auto& p : candidates) {
        std::error_code ec;
        if (fs::exists(p, ec) && fs::is_regular_file(p, ec)) {
            return p.string();
        }
    }
    return "";
}

std::string find_flags_dir() {
    std::vector<fs::path> candidates = {
        fs::current_path() / "flags",
        fs::path(get_executable_dir()) / "flags",
        fs::path(get_executable_dir()) / ".." / ".." / "flags"
    };
    for (const auto& p : candidates) {
        std::error_code ec;
        if (fs::exists(p, ec) && fs::is_directory(p, ec)) {
            return p.string();
        }
    }
    return "";
}

bool is_safe_svg_filename(const std::string& name) {
    if (name.size() < 5 || name.size() > 64) return false;
    if (name.compare(name.size() - 4, 4, ".svg") != 0) return false;
    const size_t stem_len = name.size() - 4;
    for (size_t i = 0; i < stem_len; ++i) {
        unsigned char c = static_cast<unsigned char>(name[i]);
        bool ok = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
        if (!ok) return false;
    }
    return true;
}

// ============================================================================
// HTTP/1.1 & Sockets
// ============================================================================

void ensure_network_init() {
#ifdef _WIN32
    static bool initialized = false;
    if (!initialized) {
        WSADATA wsaData;
        WSAStartup(MAKEWORD(2, 2), &wsaData);
        initialized = true;
    }
#endif
}

void set_socket_timeout_ms(socket_t sock, int recv_ms, int send_ms) {
#ifdef _WIN32
    DWORD r = static_cast<DWORD>(recv_ms);
    DWORD s = static_cast<DWORD>(send_ms);
    setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&r), sizeof(r));
    setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&s), sizeof(s));
#else
    struct timeval tv_r{ recv_ms / 1000, (recv_ms % 1000) * 1000 };
    struct timeval tv_s{ send_ms / 1000, (send_ms % 1000) * 1000 };
    setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv_r, sizeof(tv_r));
    setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, &tv_s, sizeof(tv_s));
#endif
}

bool send_all(socket_t sock, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        int n = send(sock, data + sent, static_cast<int>(len - sent), 0);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_str(socket_t sock, const std::string& s) {
    return send_all(sock, s.data(), s.size());
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string query;
    std::map<std::string, std::string> headers;
    std::string body;
    bool valid = false;
};

std::string query_param(const std::string& query, const std::string& key, const std::string& def = "") {
    if (query.empty() || key.empty()) return def;
    std::string pat = key + "=";
    size_t pos = 0;
    while ((pos = query.find(pat, pos)) != std::string::npos) {
        if (pos == 0 || query[pos - 1] == '&') {
            size_t start = pos + pat.size();
            size_t end = query.find('&', start);
            return (end == std::string::npos) ? query.substr(start) : query.substr(start, end - start);
        }
        pos += pat.size();
    }
    return def;
}

bool decode_chunked_body(const std::string& raw, std::string& out, bool& complete) {
    out.clear();
    complete = false;
    size_t pos = 0;
    while (pos < raw.size()) {
        size_t line_end = raw.find("\r\n", pos);
        if (line_end == std::string::npos) return true; // esperar más datos
        std::string size_str = raw.substr(pos, line_end - pos);
        size_t semi = size_str.find(';');
        if (semi != std::string::npos) size_str = size_str.substr(0, semi);
        size_str = trim_copy(size_str);
        if (size_str.empty()) return false;
        char* endptr = nullptr;
        unsigned long chunk_size = std::strtoul(size_str.c_str(), &endptr, 16);
        if (endptr == size_str.c_str()) return false;
        pos = line_end + 2;
        if (chunk_size == 0) {
            if (raw.size() >= pos + 2) {
                complete = true;
            }
            return true;
        }
        if (pos + chunk_size + 2 > raw.size()) {
            return true; // esperar más datos
        }
        out.append(raw, pos, chunk_size);
        pos += chunk_size + 2;
    }
    return true;
}

HttpRequest read_http_request(socket_t sock) {
    constexpr size_t MAX_BODY_BYTES = 32 * 1024 * 1024;
    HttpRequest req;
    std::string buffer;
    std::vector<char> chunk(65536);

    size_t header_end = std::string::npos;
    size_t sep_len = 0;
    size_t content_length = 0;
    bool is_chunked = false;
    bool sent_100_continue = false;

    while (true) {
        int n = recv(sock, chunk.data(), static_cast<int>(chunk.size()), 0);
        if (n <= 0) break;
        buffer.append(chunk.data(), static_cast<size_t>(n));
        if (buffer.size() > MAX_BODY_BYTES + 65536) {
            return req;
        }

        if (header_end == std::string::npos) {
            size_t p_crlf = buffer.find("\r\n\r\n");
            size_t p_lf = buffer.find("\n\n");
            if (p_crlf != std::string::npos && (p_lf == std::string::npos || p_crlf < p_lf)) {
                header_end = p_crlf;
                sep_len = 4;
            } else if (p_lf != std::string::npos) {
                header_end = p_lf;
                sep_len = 2;
            }

            if (header_end != std::string::npos) {
                std::string hdr_block = buffer.substr(0, header_end);
                std::istringstream hss(hdr_block);
                std::string line;
                if (!std::getline(hss, line)) return req;
                if (!line.empty() && line.back() == '\r') line.pop_back();
                {
                    std::istringstream rls(line);
                    std::string target, version;
                    if (!(rls >> req.method >> target >> version)) return req;
                    req.method = to_lower(req.method);
                    for (char& c : req.method) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
                    size_t q = target.find('?');
                    if (q == std::string::npos) {
                        req.path = target;
                        req.query.clear();
                    } else {
                        req.path = target.substr(0, q);
                        req.query = target.substr(q + 1);
                    }
                }

                while (std::getline(hss, line)) {
                    if (!line.empty() && line.back() == '\r') line.pop_back();
                    size_t colon = line.find(':');
                    if (colon == std::string::npos) continue;
                    std::string k = to_lower(trim_copy(line.substr(0, colon)));
                    std::string v = trim_copy(line.substr(colon + 1));
                    req.headers[k] = v;
                }

                auto it_cl = req.headers.find("content-length");
                if (it_cl != req.headers.end()) {
                    content_length = static_cast<size_t>(std::strtoull(it_cl->second.c_str(), nullptr, 10));
                    if (content_length > MAX_BODY_BYTES) return req;
                }
                auto it_te = req.headers.find("transfer-encoding");
                if (it_te != req.headers.end() && to_lower(it_te->second).find("chunked") != std::string::npos) {
                    is_chunked = true;
                }
                auto it_exp = req.headers.find("expect");
                if (!sent_100_continue && it_exp != req.headers.end() &&
                    to_lower(it_exp->second).find("100-continue") != std::string::npos) {
                    send_str(sock, "HTTP/1.1 100 Continue\r\n\r\n");
                    sent_100_continue = true;
                }
            }
        }

        if (header_end != std::string::npos) {
            size_t body_start = header_end + sep_len;
            if (is_chunked) {
                std::string decoded;
                bool complete = false;
                if (!decode_chunked_body(buffer.substr(body_start), decoded, complete)) {
                    return req;
                }
                if (complete) {
                    req.body = std::move(decoded);
                    req.valid = true;
                    return req;
                }
            } else {
                if (buffer.size() >= body_start + content_length) {
                    req.body = buffer.substr(body_start, content_length);
                    req.valid = true;
                    return req;
                }
            }
        }
    }
    return req;
}

std::string cors_headers() {
    return
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization, X-API-Key\r\n"
        "Access-Control-Max-Age: 86400\r\n";
}

void send_http_response(socket_t sock, int code, const std::string& status,
                        const std::string& content_type, const std::string& body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << code << " " << status << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << cors_headers()
        << "Cache-Control: no-store\r\n"
        << "Connection: close\r\n"
        << "Content-Length: " << body.size() << "\r\n\r\n";
    send_str(sock, oss.str());
    if (!body.empty()) {
        send_all(sock, body.data(), body.size());
    }
}

void send_json_error(socket_t sock, int code, const std::string& status,
                     const std::string& msg, const std::string& err_type = "invalid_request_error") {
    std::string body = "{\"error\":{\"message\":\"" + json_escape(msg) +
                       "\",\"type\":\"" + json_escape(err_type) + "\"}}";
    send_http_response(sock, code, status, "application/json; charset=utf-8", body);
}

int64_t unix_timestamp() {
    return std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

void handle_client(socket_t sock, ServerContext& ctx) {
    set_socket_timeout_ms(sock, 60000, 60000);
    HttpRequest req = read_http_request(sock);
    if (!req.valid) {
        return;
    }

    if (req.method == "OPTIONS") {
        send_http_response(sock, 204, "No Content", "text/plain; charset=utf-8", "");
        return;
    }

    // GET /health
    if (req.method == "GET" && req.path == "/health") {
        EngineState st = ctx.state.load();
        const std::string stt_flag = ctx.stt_ready.load() ? "true" : "false";
        if (st == EngineState::Ready) {
            send_http_response(sock, 200, "OK", "application/json; charset=utf-8",
                               "{\"status\":\"ok\",\"stt_ready\":" + stt_flag + "}");
        } else if (st == EngineState::Loading) {
            send_http_response(sock, 503, "Service Unavailable", "application/json; charset=utf-8",
                               "{\"status\":\"loading\",\"stt_ready\":" + stt_flag + "}");
        } else {
            send_http_response(sock, 500, "Internal Server Error", "application/json; charset=utf-8",
                               "{\"status\":\"error\",\"stt_ready\":" + stt_flag + ",\"error\":\"" + json_escape(ctx.load_error) + "\"}");
        }
        return;
    }

    // GET /v1/audio/live-pc -> Captura de sonido del PC (Windows WASAPI Loopback) + Whisper STT SSE
    if (req.method == "GET" && req.path == "/v1/audio/live-pc") {
#ifdef _WIN32
        if (!ctx.stt_ready.load() || !ctx.stt) {
            send_json_error(sock, 503, "Service Unavailable", "El motor de transcripcion Whisper (STT) no esta disponible.", "server_error");
            return;
        }

        std::string req_lang = query_param(req.query, "lang", "auto");
        if (req_lang.empty()) req_lang = "auto";
        {
            size_t dash = req_lang.find('-');
            if (dash != std::string::npos) req_lang = req_lang.substr(0, dash);
            req_lang = to_lower(req_lang);
        }

        const uint64_t my_session = ++ctx.active_pc_session;

        std::ostringstream hdr;
        hdr << "HTTP/1.1 200 OK\r\n"
            << "Content-Type: text/event-stream; charset=utf-8\r\n"
            << "Cache-Control: no-cache\r\n"
            << cors_headers()
            << "Connection: close\r\n\r\n";
        if (!send_str(sock, hdr.str())) {
            return;
        }

        set_socket_timeout_ms(sock, 5000, 15000);

        std::mutex pcm_mutex;
        std::vector<float> incoming_pcm;
        std::atomic<bool> capture_running{ true };
        std::atomic<bool> capture_failed{ false };
        std::string capture_error;

        std::thread cap_thread([&]() {
            HRESULT hr_com = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
            const bool com_init = (hr_com == S_OK || hr_com == S_FALSE);

            IMMDeviceEnumerator* enumerator = nullptr;
            IMMDevice* device = nullptr;
            IAudioClient* audio_client = nullptr;
            IAudioCaptureClient* capture_client = nullptr;
            WAVEFORMATEX* pwfx = nullptr;

            auto fail_cap = [&](const std::string& msg) {
                std::lock_guard<std::mutex> lk(pcm_mutex);
                capture_error = msg;
                capture_failed.store(true);
            };

            HRESULT hr = CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL,
                                          __uuidof(IMMDeviceEnumerator), reinterpret_cast<void**>(&enumerator));
            if (FAILED(hr) || !enumerator) {
                fail_cap("No se pudo crear MMDeviceEnumerator de Windows.");
            } else {
                hr = enumerator->GetDefaultAudioEndpoint(eRender, eConsole, &device);
                if (FAILED(hr) || !device) {
                    fail_cap("No se encontro dispositivo de salida de audio predeterminado.");
                } else {
                    hr = device->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr, reinterpret_cast<void**>(&audio_client));
                    if (FAILED(hr) || !audio_client) {
                        fail_cap("No se pudo activar IAudioClient para loopback.");
                    } else {
                        hr = audio_client->GetMixFormat(&pwfx);
                        if (FAILED(hr) || !pwfx) {
                            fail_cap("No se pudo obtener el formato de audio WASAPI.");
                        } else {
                            hr = audio_client->Initialize(
                                AUDCLNT_SHAREMODE_SHARED,
                                AUDCLNT_STREAMFLAGS_LOOPBACK,
                                10000000, // 1s buffer
                                0,
                                pwfx,
                                nullptr
                            );
                            if (FAILED(hr)) {
                                fail_cap("No se pudo inicializar captura loopback de audio del PC.");
                            } else {
                                hr = audio_client->GetService(__uuidof(IAudioCaptureClient), reinterpret_cast<void**>(&capture_client));
                                if (FAILED(hr) || !capture_client) {
                                    fail_cap("No se pudo obtener IAudioCaptureClient.");
                                } else {
                                    hr = audio_client->Start();
                                    if (FAILED(hr)) {
                                        fail_cap("No se pudo iniciar la captura de audio del PC.");
                                    } else {
                                        const int channels = std::max(1, static_cast<int>(pwfx->nChannels));
                                        const int sample_rate = std::max(8000, static_cast<int>(pwfx->nSamplesPerSec));
                                        bool is_float = (pwfx->wFormatTag == WAVE_FORMAT_IEEE_FLOAT);
                                        if (pwfx->wFormatTag == WAVE_FORMAT_EXTENSIBLE && pwfx->cbSize >= 22) {
                                            const WAVEFORMATEXTENSIBLE* ext = reinterpret_cast<const WAVEFORMATEXTENSIBLE*>(pwfx);
                                            if (IsEqualGUID(ext->SubFormat, KSDATAFORMAT_SUBTYPE_IEEE_FLOAT)) {
                                                is_float = true;
                                            }
                                        }
                                        const bool is_int16 = !is_float && (pwfx->wBitsPerSample == 16);
                                        const double step = static_cast<double>(sample_rate) / 16000.0;
                                        double src_pos = 0.0;
                                        std::vector<float> mono;

                                        while (capture_running.load() && ctx.active_pc_session.load() == my_session) {
                                            UINT32 packet_frames = 0;
                                            if (FAILED(capture_client->GetNextPacketSize(&packet_frames))) break;
                                            if (packet_frames == 0) {
                                                Sleep(15);
                                                continue;
                                            }
                                            while (packet_frames > 0 && capture_running.load() && ctx.active_pc_session.load() == my_session) {
                                                BYTE* pdata = nullptr;
                                                UINT32 num_frames = 0;
                                                DWORD flags = 0;
                                                if (FAILED(capture_client->GetBuffer(&pdata, &num_frames, &flags, nullptr, nullptr))) break;

                                                if (num_frames > 0) {
                                                    mono.resize(num_frames);
                                                    if ((flags & AUDCLNT_BUFFERFLAGS_SILENT) || !pdata) {
                                                        std::fill(mono.begin(), mono.end(), 0.0f);
                                                    } else if (is_float) {
                                                        const float* fp = reinterpret_cast<const float*>(pdata);
                                                        for (UINT32 f = 0; f < num_frames; ++f) {
                                                            float sum = 0.0f;
                                                            for (int c = 0; c < channels; ++c) sum += fp[f * channels + c];
                                                            mono[f] = sum / static_cast<float>(channels);
                                                        }
                                                    } else if (is_int16) {
                                                        const int16_t* ip = reinterpret_cast<const int16_t*>(pdata);
                                                        for (UINT32 f = 0; f < num_frames; ++f) {
                                                            float sum = 0.0f;
                                                            for (int c = 0; c < channels; ++c) sum += static_cast<float>(ip[f * channels + c]) / 32768.0f;
                                                            mono[f] = sum / static_cast<float>(channels);
                                                        }
                                                    } else {
                                                        std::fill(mono.begin(), mono.end(), 0.0f);
                                                    }

                                                    std::vector<float> out_16k;
                                                    out_16k.reserve(static_cast<size_t>(num_frames / step) + 4);
                                                    while (src_pos < static_cast<double>(num_frames)) {
                                                        size_t i0 = static_cast<size_t>(src_pos);
                                                        size_t i1 = std::min(i0 + 1, static_cast<size_t>(num_frames - 1));
                                                        float frac = static_cast<float>(src_pos - static_cast<double>(i0));
                                                        out_16k.push_back(mono[i0] * (1.0f - frac) + mono[i1] * frac);
                                                        src_pos += step;
                                                    }
                                                    src_pos -= static_cast<double>(num_frames);

                                                    if (!out_16k.empty()) {
                                                        std::lock_guard<std::mutex> lk(pcm_mutex);
                                                        incoming_pcm.insert(incoming_pcm.end(), out_16k.begin(), out_16k.end());
                                                    }
                                                }

                                                capture_client->ReleaseBuffer(num_frames);
                                                if (FAILED(capture_client->GetNextPacketSize(&packet_frames))) break;
                                            }
                                        }
                                        audio_client->Stop();
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if (pwfx) CoTaskMemFree(pwfx);
            if (capture_client) capture_client->Release();
            if (audio_client) audio_client->Release();
            if (device) device->Release();
            if (enumerator) enumerator->Release();
            if (com_init) CoUninitialize();
        });

        // Esperar brevemente por posible fallo inmediato de inicializacion
        for (int i = 0; i < 10 && !capture_failed.load(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
        if (capture_failed.load()) {
            capture_running.store(false);
            if (cap_thread.joinable()) cap_thread.join();
            std::string err_ev = "data: {\"type\":\"error\",\"error\":\"" + json_escape(capture_error) + "\"}\n\n";
            send_str(sock, err_ev);
            return;
        }

        if (!send_str(sock, "data: {\"type\":\"ready\"}\n\n")) {
            capture_running.store(false);
            if (cap_thread.joinable()) cap_thread.join();
            return;
        }

        std::vector<float> pre_roll;
        std::vector<float> speech_buf;
        constexpr size_t MAX_PRE_ROLL = 4800;     // 300 ms a 16 kHz
        constexpr size_t MIN_SPEECH_SAMPLES = 6400; // 400 ms
        constexpr size_t MAX_SPEECH_SAMPLES = 72000; // 4.5 s maximo por bloque
        bool has_speech = false;
        auto last_speech_time = std::chrono::steady_clock::now();
        auto last_ping_time = std::chrono::steady_clock::now();

        auto flush_to_whisper = [&]() -> bool {
            if (speech_buf.size() < MIN_SPEECH_SAMPLES) {
                speech_buf.clear();
                has_speech = false;
                return true;
            }
            char text_buf[4096];
            char lang_buf[32];
            int n = 0;
            {
                std::lock_guard<std::mutex> slk(ctx.stt_mutex);
                n = stt_whisper_transcribe(
                    ctx.stt,
                    speech_buf.data(),
                    static_cast<int>(speech_buf.size()),
                    req_lang.c_str(),
                    text_buf, sizeof(text_buf),
                    lang_buf, sizeof(lang_buf)
                );
            }
            speech_buf.clear();
            has_speech = false;
            if (n > 0 && text_buf[0] != '\0') {
                std::ostringstream ev;
                ev << "data: {\"type\":\"transcript\",\"text\":\"" << json_escape(text_buf)
                   << "\",\"lang\":\"" << json_escape(lang_buf) << "\"}\n\n";
                if (!send_str(sock, ev.str())) {
                    return false;
                }
                last_ping_time = std::chrono::steady_clock::now();
            }
            return true;
        };

        while (ctx.active_pc_session.load() == my_session && !capture_failed.load()) {
            std::vector<float> chunk;
            {
                std::lock_guard<std::mutex> lk(pcm_mutex);
                if (!incoming_pcm.empty()) {
                    chunk.swap(incoming_pcm);
                }
            }

            auto now = std::chrono::steady_clock::now();
            if (!chunk.empty()) {
                double sum_sq = 0.0;
                for (float s : chunk) sum_sq += static_cast<double>(s) * static_cast<double>(s);
                float rms = static_cast<float>(std::sqrt(sum_sq / static_cast<double>(chunk.size())));

                if (rms > 0.008f) {
                    if (!has_speech) {
                        has_speech = true;
                        if (!pre_roll.empty()) {
                            speech_buf.insert(speech_buf.end(), pre_roll.begin(), pre_roll.end());
                            pre_roll.clear();
                        }
                    }
                    last_speech_time = now;
                    speech_buf.insert(speech_buf.end(), chunk.begin(), chunk.end());
                } else if (has_speech) {
                    speech_buf.insert(speech_buf.end(), chunk.begin(), chunk.end());
                } else {
                    pre_roll.insert(pre_roll.end(), chunk.begin(), chunk.end());
                    if (pre_roll.size() > MAX_PRE_ROLL) {
                        pre_roll.erase(pre_roll.begin(), pre_roll.begin() + (pre_roll.size() - MAX_PRE_ROLL));
                    }
                }
            }

            if (has_speech) {
                auto silence_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_speech_time).count();
                if (speech_buf.size() >= MAX_SPEECH_SAMPLES ||
                    (silence_ms >= 750 && speech_buf.size() >= MIN_SPEECH_SAMPLES)) {
                    if (!flush_to_whisper()) break;
                }
            }

            if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_ping_time).count() >= 1500) {
                if (!send_str(sock, ": ping\n\n")) break;
                last_ping_time = now;
            }

            std::this_thread::sleep_for(std::chrono::milliseconds(40));
        }

        capture_running.store(false);
        if (cap_thread.joinable()) cap_thread.join();
        return;
#else
        send_json_error(sock, 501, "Not Implemented", "Captura de audio del PC disponible solo en Windows.");
        return;
#endif
    }

    // GET / -> servir local_translator.html si existe
    if (req.method == "GET" && req.path == "/") {
        std::string html_path = find_translator_html();
        if (!html_path.empty()) {
            std::ifstream ifs(html_path, std::ios::binary);
            if (ifs) {
                std::ostringstream ss;
                ss << ifs.rdbuf();
                send_http_response(sock, 200, "OK", "text/html; charset=utf-8", ss.str());
                return;
            }
        }
        send_http_response(sock, 200, "OK", "application/json; charset=utf-8",
                           "{\"status\":\"ok\",\"service\":\"traductor-server\"}");
        return;
    }

    // GET /flags/<name>.svg -> servir banderas SVG locales
    if (req.method == "GET" && req.path.rfind("/flags/", 0) == 0) {
        std::string fname = req.path.substr(7);
        if (is_safe_svg_filename(fname)) {
            std::string flags_dir = find_flags_dir();
            if (!flags_dir.empty()) {
                fs::path svg_path = fs::path(flags_dir) / fname;
                std::error_code ec;
                if (fs::exists(svg_path, ec) && fs::is_regular_file(svg_path, ec)) {
                    std::ifstream ifs(svg_path, std::ios::binary);
                    if (ifs) {
                        std::ostringstream ss;
                        ss << ifs.rdbuf();
                        send_http_response(sock, 200, "OK", "image/svg+xml; charset=utf-8", ss.str());
                        return;
                    }
                }
            }
        }
        send_json_error(sock, 404, "Not Found", "Bandera no encontrada");
        return;
    }

    // GET /v1/models o /models
    if (req.method == "GET" && (req.path == "/v1/models" || req.path == "/models")) {
        EngineState st = ctx.state.load();
        if (st == EngineState::Loading) {
            send_json_error(sock, 503, "Service Unavailable", "El modelo aun se esta cargando", "server_error");
            return;
        }
        if (st == EngineState::Failed) {
            send_json_error(sock, 500, "Internal Server Error", ctx.load_error, "server_error");
            return;
        }
        std::string body = "{\"object\":\"list\",\"data\":[{\"id\":\"" +
                           json_escape(ctx.model_alias) +
                           "\",\"object\":\"model\",\"owned_by\":\"local\"}]}";
        send_http_response(sock, 200, "OK", "application/json; charset=utf-8", body);
        return;
    }

    // POST /v1/chat/completions (también acepta /chat/completions)
    if (req.method == "POST" && (req.path == "/v1/chat/completions" || req.path == "/chat/completions")) {
        EngineState st = ctx.state.load();
        if (st == EngineState::Loading) {
            send_json_error(sock, 503, "Service Unavailable", "El modelo aun se esta cargando", "server_error");
            return;
        }
        if (st == EngineState::Failed) {
            send_json_error(sock, 500, "Internal Server Error", ctx.load_error, "server_error");
            return;
        }

        JsonValue root;
        JsonParser parser(req.body);
        if (!parser.parse(root) || root.type != JsonValue::Object) {
            send_json_error(sock, 400, "Bad Request", "Cuerpo JSON invalido");
            return;
        }

        const JsonValue* msgs_val = root.get("messages");
        if (!msgs_val || msgs_val->type != JsonValue::Array || msgs_val->arr_val.empty()) {
            send_json_error(sock, 400, "Bad Request", "El campo 'messages' es obligatorio y debe ser un array no vacio");
            return;
        }

        std::vector<llm_comms::ChatMessage> messages;
        for (const auto& item : msgs_val->arr_val) {
            if (item.type != JsonValue::Object) {
                send_json_error(sock, 400, "Bad Request", "Cada mensaje debe ser un objeto JSON");
                return;
            }
            std::string role = item.get_string("role", "user");
            const JsonValue* content_val = item.get("content");
            if (!content_val) {
                send_json_error(sock, 400, "Bad Request", "Falta 'content' en un mensaje");
                return;
            }

            std::string content_text;
            if (content_val->type == JsonValue::String) {
                content_text = content_val->str_val;
            } else if (content_val->type == JsonValue::Array) {
                for (const auto& part : content_val->arr_val) {
                    if (part.type != JsonValue::Object) continue;
                    std::string ptype = part.get_string("type");
                    if (ptype == "image_url" || ptype == "image") {
                        send_json_error(sock, 400, "Bad Request",
                                        "El motor local solo soporta texto; las imagenes y PDFs escaneados no son compatibles sin proyector de vision.");
                        return;
                    }
                    if (ptype == "text") {
                        if (!content_text.empty()) content_text += "\n";
                        content_text += part.get_string("text");
                    }
                }
            } else {
                send_json_error(sock, 400, "Bad Request", "Tipo de 'content' no soportado");
                return;
            }

            messages.push_back({ std::move(role), std::move(content_text) });
        }

        bool stream = root.get_bool("stream", false);
        float temperature = static_cast<float>(root.get_number("temperature", 0.0));
        float top_p = static_cast<float>(root.get_number("top_p", 0.95));
        int max_tokens = static_cast<int>(root.get_number("max_tokens", 2048));
        if (max_tokens <= 0) max_tokens = 2048;

        llm_comms::GenerateOptions opts;
        opts.raw_output = true;
        opts.max_tokens = max_tokens;
        opts.temperature = temperature;
        opts.top_p = top_p;

        const int64_t created_ts = unix_timestamp();
        const std::string comp_id = "chatcmpl-" + std::to_string(created_ts);

        // Desactivar timeout corto durante inferencia / streaming
        set_socket_timeout_ms(sock, 600000, 600000);

        if (!stream) {
            std::string reply;
            std::string err;
            {
                std::lock_guard<std::mutex> lock(ctx.infer_mutex);
                reply = ctx.client.send_chat(messages, opts);
                if (reply.empty()) err = ctx.client.get_last_error();
            }
            if (reply.empty() && !err.empty()) {
                send_json_error(sock, 500, "Internal Server Error", err, "server_error");
                return;
            }

            std::ostringstream oss;
            oss << "{\"id\":\"" << comp_id << "\""
                << ",\"object\":\"chat.completion\""
                << ",\"created\":" << created_ts
                << ",\"model\":\"" << json_escape(ctx.model_alias) << "\""
                << ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
                << json_escape(reply) << "\"},\"finish_reason\":\"stop\"}]}";
            send_http_response(sock, 200, "OK", "application/json; charset=utf-8", oss.str());
            return;
        }

        // Streaming SSE (Server-Sent Events)
        std::ostringstream hdr;
        hdr << "HTTP/1.1 200 OK\r\n"
            << "Content-Type: text/event-stream; charset=utf-8\r\n"
            << "Cache-Control: no-cache\r\n"
            << cors_headers()
            << "Connection: close\r\n\r\n";
        if (!send_str(sock, hdr.str())) {
            return;
        }

        bool client_disconnected = false;
        opts.stream_cb = [&](const std::string& token) -> bool {
            if (token.empty()) return true;
            std::ostringstream ev;
            ev << "data: {\"id\":\"" << comp_id << "\""
               << ",\"object\":\"chat.completion.chunk\""
               << ",\"created\":" << created_ts
               << ",\"model\":\"" << json_escape(ctx.model_alias) << "\""
               << ",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" << json_escape(token)
               << "\"},\"finish_reason\":null}]}\n\n";
            if (!send_str(sock, ev.str())) {
                client_disconnected = true;
                return false;
            }
            return true;
        };

        {
            std::lock_guard<std::mutex> lock(ctx.infer_mutex);
            ctx.client.send_chat(messages, opts);
        }

        if (!client_disconnected) {
            std::ostringstream end_ev;
            end_ev << "data: {\"id\":\"" << comp_id << "\""
                   << ",\"object\":\"chat.completion.chunk\""
                   << ",\"created\":" << created_ts
                   << ",\"model\":\"" << json_escape(ctx.model_alias) << "\""
                   << ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"
                   << "data: [DONE]\n\n";
            send_str(sock, end_ev.str());
        }
        return;
    }

    send_json_error(sock, 404, "Not Found", "Endpoint no encontrado: " + req.path);
}

} // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif

    std::string host = "127.0.0.1";
    int port = 8080;
    std::string model_path;
    std::string stt_model_path;
    std::string alias = "translategemma-4b";
    int ctx_size = 4096;
    int threads = 0;
    int gpu_layers = 0;
    bool no_stt = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if ((arg == "-m" || arg == "--model") && i + 1 < argc) {
            model_path = argv[++i];
        } else if (arg == "--stt-model" && i + 1 < argc) {
            stt_model_path = argv[++i];
        } else if (arg == "--host" && i + 1 < argc) {
            host = argv[++i];
        } else if ((arg == "-p" || arg == "--port") && i + 1 < argc) {
            port = std::atoi(argv[++i]);
        } else if (arg == "--alias" && i + 1 < argc) {
            alias = argv[++i];
        } else if ((arg == "-c" || arg == "--ctx-size") && i + 1 < argc) {
            ctx_size = std::atoi(argv[++i]);
        } else if ((arg == "-t" || arg == "--threads") && i + 1 < argc) {
            threads = std::atoi(argv[++i]);
        } else if ((arg == "--gpu-layers" || arg == "-ngl") && i + 1 < argc) {
            gpu_layers = std::atoi(argv[++i]);
        } else if (arg == "--no-stt") {
            no_stt = true;
        } else if (arg == "--cors") {
            // CORS siempre habilitado
        }
    }

    if (gpu_layers < -1 || gpu_layers > 10000) {
        std::cerr << "ERROR: --gpu-layers fuera de rango." << std::endl;
        return 2;
    }
    if (model_path.empty()) {
        model_path = auto_discover_model();
    }
    if (model_path.empty() || !fs::exists(model_path)) {
        std::cerr << "ERROR: No se encontro ningun modelo .gguf valido." << std::endl;
        return 2;
    }

    ServerContext ctx;
    ctx.model_path = fs::absolute(model_path).string();
    if (!no_stt && stt_model_path.empty()) stt_model_path = auto_discover_stt_model();
    if (!stt_model_path.empty() && fs::exists(stt_model_path)) {
        ctx.stt_model_path = fs::absolute(stt_model_path).string();
    }
    ctx.model_alias = alias.empty() ? fs::path(model_path).stem().string() : alias;
    ctx.n_ctx = ctx_size > 0 ? ctx_size : 4096;
    ctx.n_threads = threads > 0 ? threads : 0;
    ctx.n_gpu_layers = gpu_layers;

    ensure_network_init();

    socket_t listen_sock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (listen_sock == INVALID_SOCK) {
        std::cerr << "ERROR: No se pudo crear el socket de escucha." << std::endl;
        return 1;
    }

    int opt = 1;
#ifdef _WIN32
    setsockopt(listen_sock, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));
#else
    setsockopt(listen_sock, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
#endif

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        host = "127.0.0.1";
    }

    if (bind(listen_sock, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::cerr << "ERROR: No se pudo enlazar http://" << host << ":" << port
                  << " (puede haber otro servidor escuchando en el mismo puerto)." << std::endl;
        CLOSE_SOCK(listen_sock);
        return 1;
    }

    if (listen(listen_sock, 32) != 0) {
        std::cerr << "ERROR: Fallo al escuchar en http://" << host << ":" << port << std::endl;
        CLOSE_SOCK(listen_sock);
        return 1;
    }

    std::cout << "================================================" << std::endl;
    std::cout << "  AmiBot Traductor - Servidor Local (llm_comms) " << std::endl;
    std::cout << "================================================" << std::endl;
    std::cout << "[*] Modelo:   " << ctx.model_path << std::endl;
    std::cout << "[*] Alias:    " << ctx.model_alias << std::endl;
    std::cout << "[*] Contexto: " << ctx.n_ctx << std::endl;
    std::cout << "[*] GPU layers: " << ctx.n_gpu_layers << std::endl;
    if (no_stt) std::cout << "[*] STT: deshabilitado" << std::endl;
    std::cout << "[+] HTTP:     http://" << host << ":" << port << "/v1" << std::endl;
    std::cout << "[*] Cargando modelo GGUF en memoria..." << std::endl;

    std::thread loader([&ctx]() {
        llm_comms::Config cfg;
        cfg.model_path = ctx.model_path;
        cfg.n_ctx = ctx.n_ctx;
        cfg.n_gpu_layers = ctx.n_gpu_layers;
        cfg.n_threads = ctx.n_threads;
        cfg.verbose = false;

        if (ctx.client.init(cfg)) {
            ctx.state.store(EngineState::Ready);
            std::cout << "[+] Modelo listo para traducir." << std::endl;
        } else {
            ctx.load_error = ctx.client.get_last_error();
            if (ctx.load_error.empty()) ctx.load_error = "Error al cargar el modelo GGUF.";
            ctx.state.store(EngineState::Failed);
            std::cerr << "[-] " << ctx.load_error << std::endl;
        }

        if (!ctx.stt_model_path.empty()) {
            std::cout << "[*] Cargando Whisper STT: " << ctx.stt_model_path << std::endl;
            stt_whisper_handle stt = stt_whisper_create();
            if (stt && stt_whisper_init(stt, ctx.stt_model_path.c_str(), ctx.n_threads) == 0) {
                ctx.stt = stt;
                ctx.stt_ready.store(true);
                std::cout << "[+] Whisper STT listo para audio del PC." << std::endl;
            } else {
                if (stt) stt_whisper_destroy(stt);
                std::cerr << "[-] No se pudo cargar el modelo Whisper STT." << std::endl;
            }
        }
    });
    loader.detach();

    while (true) {
        sockaddr_in client_addr{};
#ifdef _WIN32
        int client_len = sizeof(client_addr);
#else
        socklen_t client_len = sizeof(client_addr);
#endif
        socket_t client_sock = accept(listen_sock, reinterpret_cast<sockaddr*>(&client_addr), &client_len);
        if (client_sock == INVALID_SOCK) {
            continue;
        }
        int nodelay = 1;
#ifdef _WIN32
        setsockopt(client_sock, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
#else
        setsockopt(client_sock, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
#endif
        std::thread([client_sock, &ctx]() {
            handle_client(client_sock, ctx);
            CLOSE_SOCK(client_sock);
        }).detach();
    }

    CLOSE_SOCK(listen_sock);
    return 0;
}
