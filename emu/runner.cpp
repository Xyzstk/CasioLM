#include "Emulator.hpp"
#include "Chipset/Chipset.hpp"
#include "Chipset/CPU.hpp"
#include "Gui/ui.hpp"
#include <filesystem>
#include <iostream>
#include <fstream>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <cstdlib>
#include <array>

using namespace casioemu;
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;
char *n_ram_buffer = nullptr;
MMU *me_mmu = nullptr;
Emulator *m_emu = nullptr;
CodeViewer *code_viewer = nullptr;
bool CodeViewer::TryTrigBP(uint8_t, uint16_t, bool) { return false; }

void lua(Emulator &emu, std::string command) {
    if (luaL_dostring(emu.lua_state,command.c_str()) != LUA_OK)
        PANIC("Lua: %s\n",lua_tostring(emu.lua_state,-1));
}

int main(int argc,char **argv) {
    if(argc < 4) {
        std::cerr << "runner MODEL_DIRECTORY (SYMBOLS_TXT | --probe) RESULT_DIRECTORY [hex_key_code ...]\n";
        return 2;
    }
    SDL_setenv("SDL_VIDEODRIVER","dummy",1);
    if(SDL_Init(SDL_INIT_VIDEO|SDL_INIT_TIMER) || IMG_Init(IMG_INIT_PNG)!=IMG_INIT_PNG) return 3;
    fs::path out=argv[3];
    fs::create_directories(out);
    if(fs::file_size(fs::path(argv[1])/"rom.bin")!=393216) PANIC("Incorrect ROM size\n");
    std::map<std::string,unsigned> symbols;
    std::ifstream symbol_file(argv[2]);
    std::string name;
    unsigned address;
    while(symbol_file >> name >> std::hex >> address) symbols[name]=address;
    std::map<std::string,std::string> args{{"model",argv[1]},{"strict_memory","1"},{"paused","1"},{"pause_on_mem_error","1"}};
    auto &emu=*new Emulator(args,true);
    m_emu=&emu;
    std::lock_guard<decltype(emu.access_mx)> lock(emu.access_mx);
    emu.SetPaused(false);
    auto &mmu=emu.chipset.mmu;
    auto &cpu=emu.chipset.cpu;
    if(std::string(argv[2])=="--probe") {
        const auto *ram=reinterpret_cast<unsigned char*>(n_ram_buffer);
        unsigned stage=0;
        std::ofstream timeline(out/"probe.csv");
        timeline<<"stage,ticks\n";
        for(unsigned ticks=1;ticks<=10000000;++ticks) {
            emu.chipset.Tick();
            if(emu.GetPaused()) PANIC("Probe memory error near PC=%x\n",unsigned(cpu.reg_pc));
            if(ram[0]!=stage) {
                stage=ram[0];
                timeline<<stage<<","<<ticks<<std::endl;
                if(stage==255) {
                    std::ofstream(out/"probe.ram",std::ios::binary).write(n_ram_buffer,24576);
                    std::_Exit(0);
                }
            }
        }
        PANIC("Probe timeout at stage %u PC=%x\n",stage,unsigned(cpu.reg_pc));
    }
    struct Trace {
        unsigned writes=0;
        unsigned pc=0;
        uint8_t value=0;
    } trace;
    MMURegion flashslf;
    const bool check_clock=std::getenv("CHECK_FLASHSLF")!=nullptr;
    MMURegion dspclk;
    uint8_t scan_divider=0;
    if(check_clock) {
        emu.SetClockSpeed(20830000.f/(4*1024*1024));
        dspclk.Setup(0xf034,1,"DSPCLK readback probe",&scan_divider,
            MMURegion::DefaultRead<uint8_t>,MMURegion::DefaultWrite<uint8_t>,emu);
        flashslf.Setup(0xf09c,1,"FLASHSLF write probe",&trace,
            [](MMURegion *region,size_t) { return static_cast<Trace*>(region->userdata)->value; },
            [](MMURegion *region,size_t address,uint8_t value) {
                auto &test=*static_cast<Trace*>(region->userdata);
                test.writes++;
                test.value=value;
                test.pc=region->emulator->chipset.cpu.reg_pc;
                if(test.writes!=1 || address!=0xf09c || value!=1 || test.pc!=0x108)
                    PANIC("Unexpected FLASHSLF write at PC=%x, value=%u\n",test.pc,unsigned(value));
                std::cout<<"FLASHSLF: address=0xf09c value=1 next_pc=0x108"<<std::endl;
            },emu);
    }
    for(unsigned bank : {0u,4u}) {
        mmu.WriteData(0xf037,bank,false);
        for(unsigned row=0;row<64;row++)
            for(unsigned col=0;col<24;col++)
                mmu.WriteData(0xf800+row*32+col,bank ? 0x5a : 0xa5,false);
    }
    mmu.WriteData(0xf037,0,false);
    unsigned watched=0;
    lua_pushlightuserdata(emu.lua_state,&watched);
    lua_pushcclosure(emu.lua_state,[](lua_State *state) {
        auto &latest=*static_cast<unsigned*>(lua_touserdata(state,lua_upvalueindex(1)));
        latest=static_cast<unsigned>(lua_tointeger(state,1));
        return 0;
    },1);
    lua_setglobal(emu.lua_state,"observe");
    lua(emu,R"(
        function track(addr)
            data:watch(addr,function() observe(addr) end)
        end
        for addr=0xf030,0xf03d do track(addr) end
        for addr=0xf800,0xffff do track(addr) end
        track(0xf025)
    )");
    uint64_t power_tick=0,first_tick=0,stop_tick=0,display_tick=0;
    std::vector<unsigned> counts;
    bool timer_active=false;
    const auto *ram=reinterpret_cast<unsigned char*>(n_ram_buffer);
    const auto event=symbols.at("events")-0x9000;
    const auto stage=symbols.at("stage")-0x9000;
    const auto stackmin=symbols.at("stack_min"), stacktop=symbols.at("stack_top");
    auto word=[&](const std::string &key) {
        unsigned offset=symbols.at(key)-0x9000;
        return ram[offset]+256*ram[offset+1];
    };
    unsigned low_sp=stacktop;
    std::ofstream log(out/"timing.csv");
    log<<"step,key,ticks,wall_seconds,low_sp,stack_bytes,count,processed,best_id,chosen,stage\n";
    bool profile_pc=std::getenv("PROFILE_PC")!=nullptr;
    std::vector<uint64_t> histogram(profile_pc ? 32768 : 0);
    unsigned step=0;
    for(int arg=3;arg<argc;arg++,step++) {
        bool boot=(step==0);
        auto key=boot ? std::string("boot") : std::string(argv[arg]);
        if(!boot) for(unsigned idle=0;idle<60000;idle++) emu.chipset.Tick();
        auto start=Clock::now();
        auto before=ram[event];
        uint64_t ticks=0;
        unsigned last=255;
        bool released=boot;
        if(!boot) lua(emu,"Keyboard:PressKey("+std::to_string(std::stoul(key,nullptr,16))+")");
        bool tracing=std::getenv("TRACE_STAGE");
        while(ram[event]==before || !released) {
            watched=0;
            emu.chipset.Tick();
            if(profile_pc) ++histogram[unsigned(cpu.reg_pc)>>1];
            if(emu.GetPaused()) PANIC("Emulator memory error near PC=%x\n",unsigned(cpu.reg_pc));
            ++ticks;
            if(boot && watched) {
                if(watched==0xf025) {
                    if(mmu.ReadData(0xf025,false)) {
                        if(mmu.ReadData(0xf024,false)!=1) PANIC("Unexpected Timer0 divider\n");
                        timer_active=true;
                    } else if(timer_active) {
                        counts.push_back(mmu.ReadWord(0xf022));
                        timer_active=false;
                    }
                } else if(watched==0xf03d) {
                    if(power_tick || !(mmu.ReadData(0xf03d,false)&1)) PANIC("Bad LCD power sequence\n");
                    power_tick=ticks;
                } else if(!first_tick) {
                    first_tick=ticks;
                    if(!power_tick || counts.size()!=1 || counts[0]<0x50)
                        PANIC("LCD write before power stabilization\n");
                }
                if(watched==0xf031) {
                    unsigned mode=mmu.ReadData(0xf031,false);
                    if(!stop_tick) {
                        if(mode!=7) PANIC("Expected stop mode\n");
                        stop_tick=ticks;
                    } else {
                        if(display_tick || mode!=5 || counts.size()!=2 || counts[1]<0x5c8 ||
                           (check_clock && scan_divider!=9)) PANIC("LCD enabled too early\n");
                        display_tick=ticks;
                    }
                    uint8_t saved=mmu.ReadData(0xf037,false);
                    for(unsigned bank : {0u,4u}) {
                        mmu.WriteData(0xf037,bank,false);
                        for(unsigned row=0;row<64;row++)
                            for(unsigned col=0;col<24;col++)
                                if(mmu.ReadData(0xf800+row*32+col,false))
                                    PANIC("Uncleared bank %u row %u byte %u\n",bank,row,col);
                    }
                    mmu.WriteData(0xf037,saved,false);
                }
            }
            unsigned sp=cpu.reg_sp;
            low_sp=std::min(low_sp,sp);
            if (sp<stackmin || sp>stacktop)
                PANIC("Stack out of bounds %04x PC=%x\n", sp, unsigned(cpu.reg_pc));
            if(!released && ticks==55000) {
                lua(emu,"Keyboard:ReleaseAll()");
                released=true;
            }
            if(tracing && last!=ram[stage]) {
                last=ram[stage];
                std::cerr<<"stage "<<last<<" ticks "<<ticks<<" pc "<<std::hex<<unsigned(cpu.reg_pc)<<std::dec<<"\n";
                std::ofstream(out/("stage"+std::to_string(last)+".ram"),std::ios::binary).write(n_ram_buffer,24576);
            }
            if(ticks > ((key=="60" || key=="30" || key=="61") ? 10000000000ull : boot ? 40000000ull : 4000000ull))
                PANIC("Timeout on key %s PC=%x stage=%u\n",key.c_str(),unsigned(cpu.reg_pc),unsigned(ram[stage]));
        }
        double wall=std::chrono::duration<double>(Clock::now()-start).count();
        if(boot) {
            if(!(power_tick<first_tick && first_tick<stop_tick && stop_tick<display_tick) || timer_active)
                PANIC("Incomplete startup\n");
            if(check_clock && (first_tick-power_tick<200000 || display_tick-stop_tick<3700000))
                PANIC("Insufficient modeled LCD settling time\n");
            std::cout<<"LCD: Timer0 counts="<<counts[0]<<","<<counts[1]
                     <<" power="<<power_tick<<" first_write="<<first_tick<<" stop="<<stop_tick
                     <<" display="<<display_tick<<" DSPCLK="<<unsigned(scan_divider)
                     <<" both banks cleared before both mode writes"<<std::endl;
            lua(emu,"for addr=0xf800,0xffff do data:watch(addr,nil) end");
        }
        if(check_clock && trace.writes!=1) PANIC("Missing FLASHSLF write\n");
        std::ostringstream label;
        label<<std::setfill('0')<<std::setw(3)<<step;
        auto base=(out/label.str()).string();
        if(mmu.ReadData(0xf037,false)!=0) PANIC("LCD bank not restored on step %u\n",step);
        std::array<uint8_t,63*24> pixels;
        for(unsigned bank : {0u,4u}) {
            mmu.WriteData(0xf037,bank,false);
            for(unsigned row=0;row<64;row++) {
                for(unsigned col=0;col<24;col++) {
                    auto byte=mmu.ReadData(0xf800+32*row+col,false);
                    if(!row) {
                        if(byte) PANIC("LCD status changed on step %u bank %u\n",step,bank);
                        continue;
                    }
                    unsigned index=(row-1)*24+col;
                    if(bank && pixels[index]!=byte)
                        PANIC("LCD planes differ on step %u row %u col %u\n",step,row,col);
                    pixels[index]=byte;
                }
            }
        }
        mmu.WriteData(0xf037,0,false);
        if(profile_pc) {
            std::ofstream samples(base+".pc.csv");
            samples<<"pc,ticks\n";
            for(unsigned index=0;index<histogram.size();++index) {
                if(histogram[index]) samples<<std::hex<<index*2<<","<<std::dec<<histogram[index]<<"\n";
                histogram[index]=0;
            }
        }
        std::ofstream(base+".ram",std::ios::binary).write(n_ram_buffer,24576);
        if(!std::getenv("NO_DISPLAY")) {
            std::ofstream bitmap(base+".pbm",std::ios::binary);
            bitmap<<"P4\n192 63\n";
            bitmap.write(reinterpret_cast<const char*>(pixels.data()),pixels.size());
            emu.Frame();
            auto *display=emu.GetRenderer();
            int width,height;
            SDL_GetRendererOutputSize(display,&width,&height);
            auto *surface=SDL_CreateRGBSurfaceWithFormat(0,width,height,32,SDL_PIXELFORMAT_ARGB8888);
            if(SDL_RenderReadPixels(display,nullptr,surface->format->format,surface->pixels,surface->pitch)!=0)
                PANIC("SDL_RenderReadPixels: %s\n",SDL_GetError());
            if(IMG_SavePNG(surface,(base+".png").c_str())!=0) PANIC("IMG_SavePNG: %s\n",IMG_GetError());
            SDL_FreeSurface(surface);
        }
        std::ostringstream line;
        line<<step<<","<<key<<","<<ticks<<","<<std::fixed<<std::setprecision(6)<<wall<<","<<low_sp<<","<<stacktop-low_sp
            <<","<<word("count")<<","<<word("processed")<<","<<word("best_id")<<","<<word("chosen")<<","<<unsigned(ram[stage]);
        std::cout<<line.str()<<std::endl;
        log<<line.str()<<std::endl;
    }
    log.close();
    std::_Exit(0);
}
