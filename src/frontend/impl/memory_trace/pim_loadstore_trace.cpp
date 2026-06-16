#include <filesystem>
#include <iostream>
#include <fstream>
#include <algorithm>
#include <cctype>

#include "frontend/frontend.h"
#include "base/exception.h"

namespace Ramulator {

namespace fs = std::filesystem;

class PIMLoadStoreTrace : public IFrontEnd, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(IFrontEnd, PIMLoadStoreTrace, "PIMLoadStoreTrace", "PIM/Load/Store memory address trace.")

  private:
    struct Trace {
      int req_type;
      Addr_t addr;
      int pbk_nbg = 0;
    };
    std::vector<Trace> m_trace;

    size_t m_trace_length = 0;
    size_t m_curr_trace_idx = 0;

    size_t m_trace_count = 0;

    Logger_t m_logger;

  public:
    void init() override {
      std::string trace_path_str = param<std::string>("path").desc("Path to the load store trace file.").required();
      m_clock_ratio = param<uint>("clock_ratio").required();

      m_logger = Logging::create_logger("LoadStoreTrace");
      m_logger->info("Loading trace file {} ...", trace_path_str);
      init_trace(trace_path_str);
      m_logger->info("Loaded {} lines.", m_trace.size());
    };


    void tick() override {
      if (is_finished()) {
        return;
      }
      bool req_full = false;
      while(!req_full && !is_finished()) {
        const Trace& t = m_trace[m_curr_trace_idx];
        auto send_with_source = [&](int type) {
          Request req(t.addr, type);
          req.source_id = static_cast<int>(m_curr_trace_idx);
          return m_memory_system->send(req);
        };
        bool request_sent = false;
        switch (t.req_type) {
          case  0: request_sent = send_with_source(Request::Type::Read); break;
          case  1: request_sent = send_with_source(Request::Type::Write); break;
          case  4: request_sent = send_with_source(Request::Type::PIM_MAC_AB); break;
          case  5: request_sent = send_with_source(Request::Type::PIM_MAC_SB); break;
          case  6: request_sent = send_with_source(Request::Type::PIM_MAC_PB); break;
          case 15: {
            Request req(t.addr, Request::Type::PIM_MAC_PBK);
            req.pbk_nbg = t.pbk_nbg;
            req.source_id = static_cast<int>(m_curr_trace_idx);
            request_sent = m_memory_system->send(req);
            break;
          }
          case  7: request_sent = send_with_source(Request::Type::PIM_WR_GB); break;
          case  8: request_sent = send_with_source(Request::Type::PIM_MV_SB); break;
          case  9: request_sent = send_with_source(Request::Type::PIM_MV_GB); break;
          case 10: request_sent = send_with_source(Request::Type::PIM_SFM); break;
          case 11: request_sent = send_with_source(Request::Type::PIM_SET_MODEL); break;
          case 12: request_sent = send_with_source(Request::Type::PIM_SET_HEAD); break;
          case 13: request_sent = send_with_source(Request::Type::PIM_BARRIER); break;
          case 14: request_sent = send_with_source(Request::Type::PIM_WR_OFT); break;
          default:;
        }
        if (request_sent) {
          m_curr_trace_idx = (m_curr_trace_idx + 1) % m_trace_length;
          m_trace_count++;
        }
        else {
          req_full = true;
        }
      }
    };


  private:
    void init_trace(const std::string& file_path_str) {
      fs::path trace_path(file_path_str);
      if (!fs::exists(trace_path)) {
        throw ConfigurationError("Trace {} does not exist!", file_path_str);
      }

      std::ifstream trace_file(trace_path);
      if (!trace_file.is_open()) {
        throw ConfigurationError("Trace {} cannot be opened!", file_path_str);
      }

      std::string line;
      while (std::getline(trace_file, line)) {
        // Trim whitespace.
        line.erase(line.begin(), std::find_if(line.begin(), line.end(), [](unsigned char ch) {
          return !std::isspace(ch);
        }));
        line.erase(std::find_if(line.rbegin(), line.rend(), [](unsigned char ch) {
          return !std::isspace(ch);
        }).base(), line.end());

        if (line.empty()) {
          continue;
        }
        if (line[0] == '#') {
          continue;
        }

        std::vector<std::string> tokens;
        tokenize(tokens, line, " ");

        // TODO: Add line number here for better error messages
        if (tokens.size() < 2) {
          throw ConfigurationError("Trace {} format invalid!", file_path_str);
        }

        int req_type = -1; 
        if (tokens[0] == "LD") {
          req_type = 0;
        } else if (tokens[0] == "ST") {
          req_type = 1;
        } else if (tokens[0] == "PIM_MAC_AB") {
          req_type = 4;
        } else if (tokens[0] == "PIM_MAC_SB") {
          req_type = 5;
        } else if (tokens[0] == "PIM_MAC_PB") {
          req_type = 6;
        } else if (tokens[0] == "PIM_MAC_PBK") {
          req_type = 15;
        } else if (tokens[0] == "PIM_WR_GB") {
          req_type = 7;
        } else if (tokens[0] == "PIM_WR_OFT") {
          req_type = 14;
        } else if (tokens[0] == "PIM_MV_SB") {
          req_type = 8;
        } else if (tokens[0] == "PIM_MV_GB") {
          req_type = 9;
        } else if (tokens[0] == "PIM_SFM") {
          req_type = 10;
        } else if (tokens[0] == "PIM_SET_MODEL") {
          req_type = 11;
        } else if (tokens[0] == "PIM_SET_HEAD") {
          req_type = 12;
        } else if (tokens[0] == "PIM_BARRIER") {
          req_type = 13;
        } else {
          throw ConfigurationError("Trace {} format invalid!", file_path_str);
        }

        Addr_t addr = -1;
        if (tokens[1].compare(0, 2, "0x") == 0 | tokens[1].compare(0, 2, "0X") == 0) {
          addr = std::stoll(tokens[1].substr(2), nullptr, 16);
        } else {
          addr = std::stoll(tokens[1]);
        }
        int pbk_nbg = 0;
        if (req_type == 15 && tokens.size() >= 3) {
          if (tokens[2].compare(0, 2, "0x") == 0 | tokens[2].compare(0, 2, "0X") == 0) {
            pbk_nbg = static_cast<int>(std::stoll(tokens[2].substr(2), nullptr, 16));
          } else {
            pbk_nbg = static_cast<int>(std::stoll(tokens[2]));
          }
        }
        m_trace.push_back({req_type, addr, pbk_nbg});
      }

      trace_file.close();

      m_trace_length = m_trace.size();
    };

    // TODO: FIXME
    bool is_finished() override {
      return m_trace_count >= m_trace_length; 
    };
};

}        // namespace Ramulator
