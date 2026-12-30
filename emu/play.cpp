#include "Emulator.hpp"
#include "Chipset/Chipset.hpp"
#include "Chipset/CPU.hpp"
#include "Gui/ui.hpp"
#include "Data/EventCode.hpp"
#include <filesystem>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <fstream>
#include <vector>
#include "typing.hpp"

using namespace casioemu;
namespace fs = std::filesystem;
char *n_ram_buffer = nullptr;
MMU *me_mmu = nullptr;
Emulator *m_emu = nullptr;
CodeViewer *code_viewer = nullptr;
bool CodeViewer::TryTrigBP(uint8_t, uint16_t, bool) { return false; }

static SDL_Keycode translate(SDL_Keycode key) {
    if(key>=SDLK_KP_1 && key<=SDLK_KP_9) return SDLK_1+key-SDLK_KP_1;
    switch(key) {
        case SDLK_KP_MULTIPLY: case SDLK_ASTERISK: return SDLK_t;
        case SDLK_KP_0: return SDLK_0;
        case SDLK_KP_ENTER: return SDLK_RETURN;
        case SDLK_KP_MINUS: return SDLK_MINUS;
        case SDLK_KP_PLUS: case SDLK_PLUS: return SDLK_EQUALS;
        case SDLK_KP_PERIOD: return SDLK_PERIOD;
        case SDLK_KP_DIVIDE: return SDLK_SLASH;
        case SDLK_ESCAPE: return SDLK_SPACE;
        case SDLK_DELETE: return SDLK_BACKSPACE;
        default: return key;
    }
}

static void save_frame(Emulator &machine,const char *path) {
    machine.Frame();
    auto *display=machine.GetRenderer();
    int width,height;
    SDL_GetRendererOutputSize(display,&width,&height);
    auto *surface=SDL_CreateRGBSurfaceWithFormat(0,width,height,32,SDL_PIXELFORMAT_ARGB8888);
    if(!surface || SDL_RenderReadPixels(display,nullptr,surface->format->format,surface->pixels,surface->pitch)!=0)
        PANIC("Cannot read display: %s\n",SDL_GetError());
    if(IMG_SavePNG(surface,path)!=0) PANIC("Cannot save PNG: %s\n",IMG_GetError());
    SDL_FreeSurface(surface);
}

static void self_test(Emulator &machine, const char *path) {
    std::lock_guard<decltype(machine.access_mx)> lock(machine.access_mx);
    auto tick=[&](int total){for(int index=0;index<total;index++) machine.chipset.Tick();};
    tick(1400000);
    for (auto key : {SDLK_KP_PERIOD, SDLK_KP_MULTIPLY, SDLK_DOWN, SDLK_KP_ENTER, SDLK_KP_PLUS}) {
        SDL_Event input{};
        input.type=SDL_KEYDOWN;
        input.key.state=SDL_PRESSED;
        input.key.keysym.sym=translate(key);
        machine.UIEvent(input);
        tick(80000);
        input.type=SDL_KEYUP;
        input.key.state=SDL_RELEASED;
        machine.UIEvent(input);
        tick(key==SDLK_KP_PLUS ? 85000000 : 270000);
    }
    save_frame(machine,path);
    std::ofstream snapshot(std::string(path)+".ram",std::ios::binary);
    snapshot.write(n_ram_buffer,24576);
    snapshot.close();
}

static void send_test_input(unsigned step, bool down) {
    SDL_Event event{};
    if(step==0 || step==4) {
        event.type=down ? SDL_MOUSEBUTTONDOWN : SDL_MOUSEBUTTONUP;
        event.button.button=SDL_BUTTON_LEFT;
        event.button.state=down ? SDL_PRESSED : SDL_RELEASED;
        event.button.x=step==0 ? 207 : 564;
        event.button.y=step==0 ? 634 : 558;
    } else {
        event.type=down ? SDL_KEYDOWN : SDL_KEYUP;
        event.key.state=down ? SDL_PRESSED : SDL_RELEASED;
        event.key.keysym.sym=step==1 ? SDLK_t : step==2 ? SDLK_DOWN : step==5 ? SDLK_ESCAPE : SDLK_RETURN;
    }
    SDL_PushEvent(&event);
}

int main(int argc,char **argv) {
    bool check=argc==3 && std::string(argv[1])=="--check";
    bool live_check=argc==3 && std::string(argv[1])=="--check-live";
    bool english_check=argc==5 && std::string(argv[1])=="--check-english";
    if(check || live_check || english_check) SDL_setenv("SDL_VIDEODRIVER","dummy",1);
    if(SDL_Init(SDL_INIT_VIDEO|SDL_INIT_TIMER)!=0 || IMG_Init(IMG_INIT_PNG)!=IMG_INIT_PNG)
        PANIC("Cannot initialize SDL: %s\n",SDL_GetError());
    char *raw=SDL_GetBasePath();
    fs::path base=raw?fs::path(raw):fs::current_path();
    SDL_free(raw);
    fs::path model=base/"model";
    if(!fs::exists(model/"model.lua")) model=(base/"../../model").lexically_normal();
    if(argc==3 && std::string(argv[1])=="--model") model=fs::absolute(argv[2]);
    if(argc==2) model=fs::absolute(argv[1]);
    if(english_check) model=fs::absolute(argv[2]);
    if(!fs::exists(model/"rom.bin") || fs::file_size(model/"rom.bin")!=393216) {
        if(!check && !live_check && !english_check) SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR,"Pocket LM","Expected a model directory containing rom.bin, model.lua and interface.png.",nullptr);
        return 1;
    }
    std::map<std::string,std::string> options{{"model",model.string()},{"strict_memory","1"}};
    SDL_DisplayMode mode{};
    if(!check && !live_check && !english_check && SDL_GetCurrentDisplayMode(0,&mode)==0 && mode.h<830) {
        options["width"]="550";
        options["height"]="600";
    }
    Emulator machine(options,true);
    m_emu=&machine;
    const auto originalTitle=std::string(SDL_GetWindowTitle(machine.window));
    bool english=originalTitle.find("Pocket LM")!=std::string::npos;
    bool typing=false;
    AsciiKeys ascii;
    if(english_check) {
        if(!english) PANIC("Expected an English model\n");
        std::lock_guard<decltype(machine.access_mx)> lock(machine.access_mx);
        auto run=[&](unsigned ticks) {
            while(ticks--) machine.chipset.Tick();
        };
        run(1500000);
        ascii.append(argv[3]);
        while(ascii.busy()) {
            ascii.pump(machine,true);
            run(140000);
        }
        run(240000);
        save_frame(machine,argv[4]);
        std::ofstream snapshot(std::string(argv[4])+".ram",std::ios::binary);
        snapshot.write(n_ram_buffer,24576);
        machine.Shutdown();
        return 0;
    }
    if(check) {
        self_test(machine,argv[2]);
        machine.Shutdown();
        return 0;
    }
    {
        std::lock_guard<decltype(machine.access_mx)> lock(machine.access_mx);
        machine.SetClockSpeed(20830000.f/(4*1024*1024));
        machine.SetPaused(false);
    }
    std::map<std::string,unsigned> symbols;
    if(live_check) {
        std::ifstream stream(model.parent_path()/"build/symbols.txt");
        std::string name;
        unsigned address;
        while(stream >> name >> std::hex >> address) symbols[name]=address;
        if(symbols.empty()) PANIC("Cannot read build/symbols.txt\n");
    }
    auto status=[&](const std::string &name) {
        return static_cast<unsigned char>(n_ram_buffer[symbols.at(name)-0x9000]);
    };
    unsigned test_step=0;
    const unsigned start_time=SDL_GetTicks();
    unsigned next_input=start_time+200;
    const unsigned delay[]={50,140,50,140,50,140,50,140,40,30,50,200,60,50};
    while(machine.Running()) {
        if(live_check && SDL_GetTicks()>=next_input) {
            std::lock_guard<decltype(machine.access_mx)> lock(machine.access_mx);
            auto completed=status("events");
            if(SDL_GetTicks()-start_time>20000)
                PANIC("Live test timed out, step=%u events=%u\n",test_step,unsigned(completed));
            bool ready=(
                (test_step==0 && completed==1) ||
                ((test_step==1 || test_step==2) && completed==2) ||
                ((test_step==3 || test_step==4) && completed==3) ||
                ((test_step==5 || test_step==6) && completed==4) ||
                ((test_step==7 || test_step==8) && completed==5) ||
                ((test_step==9 || test_step==10) && status("running")) ||
                ((test_step==11 || test_step==12) && status("interrupted") && completed==6) ||
                (test_step==13 && status("running")) ||
                (test_step==14 && completed==7));
            if (test_step==14 && ready) {
                if(status("count")!=6 || status("chosen")!=2 || !status("sampling") || status("temperature")!=60)
                    PANIC("Unexpected live result\n");
                save_frame(machine,argv[2]);
                std::ofstream snapshot(std::string(argv[2])+".ram",std::ios::binary);
                snapshot.write(n_ram_buffer,24576);
                snapshot.close();
                machine.Shutdown();
                break;
            }
            if(ready) {
                send_test_input(test_step/2,(test_step&1)==0);
                next_input=SDL_GetTicks()+delay[test_step++];
            }
        }
        SDL_Event event{};
        ascii.pump(machine);
        if(!SDL_WaitEventTimeout(&event,ascii.busy()?4:50)) continue;
        switch(event.type) {
            case SDL_QUIT: machine.Shutdown(); break;
            case SDL_USEREVENT:
                if(event.user.code==CE_FRAME_REQUEST) machine.Frame();
                break;
            case SDL_WINDOWEVENT:
                if(event.window.event==SDL_WINDOWEVENT_CLOSE) machine.Shutdown();
                else if(event.window.event==SDL_WINDOWEVENT_RESIZED)
                    machine.WindowResize(event.window.data1,event.window.data2);
                else if(event.window.event==SDL_WINDOWEVENT_EXPOSED) machine.Frame();
                else if(event.window.event==SDL_WINDOWEVENT_FOCUS_LOST) {
                    ascii.cancel(machine);
                    std::lock_guard<decltype(machine.access_mx)> lock(machine.access_mx);
                    luaL_dostring(machine.lua_state,"Keyboard:ReleaseAll()");
                }
                break;
            case SDL_MOUSEBUTTONDOWN: case SDL_MOUSEBUTTONUP:
                if(!ascii.busy() && event.button.button==SDL_BUTTON_LEFT) machine.UIEvent(event);
                break;
            case SDL_TEXTINPUT:
                if(typing) ascii.append(event.text.text);
                break;
            case SDL_KEYDOWN: case SDL_KEYUP:
                if(event.key.repeat) break;
                if(english && event.key.keysym.sym==SDLK_F4) {
                    if(event.type==SDL_KEYDOWN) {
                        typing=!typing;
                        if(typing) SDL_StartTextInput();
                        else SDL_StopTextInput();
                        SDL_SetWindowTitle(machine.window,typing?"Pocket LM  /  typing: F4 exits, Enter predicts":originalTitle.c_str());
                    }
                    break;
                }
                if(typing) {
                    if(event.type==SDL_KEYDOWN) {
                        switch(event.key.keysym.sym) {
                            case SDLK_RETURN: case SDLK_KP_ENTER:
                                ascii.action((event.key.keysym.mod&KMOD_CTRL)?0x30:0x60);
                                break;
                            case SDLK_ESCAPE: ascii.cancel(machine); ascii.action(0x42); break;
                            case SDLK_BACKSPACE: ascii.action(0x32); break;
                            default: break;
                        }
                    }
                    break;
                }
                if(ascii.busy()) break;
                event.key.keysym.sym=translate(event.key.keysym.sym);
                machine.UIEvent(event);
                break;
        }
    }
    return 0;
}
