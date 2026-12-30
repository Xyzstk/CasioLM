"""Build a no-debugger test frontend against an unmodified CasioEmuX checkout.
Windows/MinGW-w64; uses exactly the SDL and Lua dependencies in emulator/libs.
"""
from pathlib import Path
import concurrent.futures as cf
import subprocess as sp
import argparse, shutil, os

HERE = Path(__file__).resolve().parent
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo',type=Path,help='CasioEmuX repository root')
    parser.add_argument('-j',type=int,default=4)
    parser.add_argument('--clean', action='store_true', help='force full rebuild')
    parser.add_argument('--lua-src',type=Path,help='Path to Lua 5.3.6 src/ (recommended for UCRT64)')
    args=parser.parse_args()
    emu=args.repo.resolve()/'emulator'
    src=emu/'src'
    out=HERE.parent/'build'/'emu'
    out.mkdir(exist_ok=True,parents=True)
    libs=emu/'libs'
    sdl=libs/'SDL2-2.26.4'/'x86_64-w64-mingw32'
    img=libs/'SDL2_image-2.6.3'/'x86_64-w64-mingw32'
    lua=libs/'lua-5.3.6'
    inc=[src,sdl/'include/SDL2',img/'include/SDL2',lua/'include',libs/'wineditline-2.206/include']
    lib=[sdl/'lib',img/'lib',lua]
    cxx=os.environ.get('CXX','g++')
    target=['--target=x86_64-w64-windows-gnu','--sysroot='+os.environ.get('MINGW_ROOT','C:/msys64/ucrt64')] if 'clang' in cxx else []
    if os.getenv('GCC_EXEC_DIR'): target.append('-B'+os.environ['GCC_EXEC_DIR']+'/')
    flags=[*target,'-std=c++20','-O3','-DNDEBUG','-include','cstdint','-include','cstring',
           '-include','algorithm','-include','cmath','-include','limits','-include','cstddef',
           *['-I'+str(entry) for entry in inc]]
    link=['-L'+str(entry) for entry in lib]+['-lmingw32','-lSDL2main','-lSDL2','-lSDL2_image','-llua53']
    core=[src/'Emulator.cpp',src/'Logger.cpp',src/'Data/ModelInfo.cpp',*sorted((src/'Chipset').glob('*.cpp')),*sorted((src/'Peripheral').glob('*.cpp'))]
    if args.lua_src:
        assert (args.lua_src/'lapi.c').exists()
        core.extend(source for source in sorted(args.lua_src.resolve().glob('*.c')) if source.stem not in ('lua','luac'))
        link.remove('-llua53')
    assert (src/'Chipset/CPU.cpp').exists()
    headers=max(source.stat().st_mtime for folder in (src,HERE) for source in folder.rglob('*.hpp'))
    def compile_one(path):
        obj=out/(path.stem+'.o')
        if args.clean or not obj.exists() or obj.stat().st_mtime < max(headers,path.stat().st_mtime,Path(__file__).stat().st_mtime):
            cmd=[os.environ.get('CC','gcc'),*target,'-std=gnu99','-O2'] if path.suffix=='.c' else [cxx,*flags]
            sp.run([*cmd,'-c',str(path),'-o',str(obj)],check=True)
        return str(obj)
    def make(files,name,extra):
        with cf.ThreadPoolExecutor(max_workers=args.j) as pool:
            objs=list(pool.map(compile_one,files))
        sp.run([cxx,*target,*objs,*link,*extra,'-o',str(out/name)],check=True)
    for dll in (emu/'dlls').glob('*.dll'):
        shutil.copyfile(dll,out/dll.name)
    for dll in ('libstdc++-6.dll','libgcc_s_seh-1.dll','libwinpthread-1.dll'):
        source=Path(os.environ.get('MINGW_ROOT','C:/msys64/ucrt64'))/'bin'/dll
        if source.exists(): shutil.copyfile(source,out/dll)
    make(core+[HERE/'runner.cpp'],'runner.exe',[])
    resources=[]
    if shutil.which('windres') and (HERE.parent/'model/flower.ico').exists():
        resource=out/'flower.o'
        sp.run(['windres','--preprocessor=gcc','--preprocessor-arg=-E','--preprocessor-arg=-xc',
                *['--preprocessor-arg='+item for item in target if item.startswith('-B')],
                '-i','icon.rc','-O','coff','-o',str(resource)],cwd=HERE.parent/'model',check=True)
        resources.append(str(resource))
    make(core+[HERE/'play.cpp'],'Daughter.exe',['-mwindows',*resources])
    print('Built in',out)
if __name__=='__main__':
    main()

