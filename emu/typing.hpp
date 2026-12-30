#pragma once
#include <array>
#include <deque>
#include <string>
#include <utility>

class AsciiKeys {
    std::deque<int> pending;
    Uint32 nextTime=0;
    bool held=false;

    void digit(int number) {
        static const int digits[]={0x64,0x00,0x10,0x20,0x01,0x11,0x21,0x02,0x12,0x22};
        pending.push_back(digits[number]);
    }

    void character(char code) {
        static const std::array<std::string,12> groups{
            ".,?!'-:;/","abc","def","ghi","jkl","mno","pqrs","tuv","wxyz",
            "\"#$%&()*+", "<=>@[\\]^_", "\x60{|}~"
        };
        if(code==' ') { digit(0);return; }
        if(code>='0' && code<='9') {
            if(code=='0') pending.push_back(0x62);
            else digit(code-'0');
            digit(0);
            return;
        }
        if(code>='A' && code<='Z') {
            pending.push_back(0x06);
            code=static_cast<char>(code-'A'+'a');
        }
        for(int group=0;group<12;group++) {
            auto slot=groups[group].find(code);
            if(slot==std::string::npos) continue;
            if(group<9) digit(group+1);
            else for(int page=9;page<=group;page++) pending.push_back(0x62);
            digit(static_cast<int>(slot)+1);
            return;
        }
    }

public:
    void append(const char *text) {
        while(*text && pending.size()<768) character(*text++);
    }
    void action(int code) {
        pending.push_back(code);
    }
    bool busy() const {return held || !pending.empty();}
    void cancel(casioemu::Emulator &machine) {
        std::lock_guard<decltype(machine.access_mx)> lock(machine.access_mx);
        pending.clear();
        if(held) luaL_dostring(machine.lua_state,"Keyboard:ReleaseAll()");
        held=false;
    }
    void pump(casioemu::Emulator &machine, bool instant=false) {
        if(!busy() || (!instant && static_cast<Sint32>(SDL_GetTicks()-nextTime)<0)) return;
        std::lock_guard<decltype(machine.access_mx)> lock(machine.access_mx);
        if(held) {
            luaL_dostring(machine.lua_state,"Keyboard:ReleaseAll()");
        } else {
            const auto command="Keyboard:PressKey("+std::to_string(pending.front())+")";
            luaL_dostring(machine.lua_state,command.c_str());
            pending.pop_front();
        }
        held=!held;
        nextTime=SDL_GetTicks()+34;
    }
};
