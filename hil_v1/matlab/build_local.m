function build_local(outputDir)
% Compile protocol codec and code-generation wrappers locally; no targets used.
root=fileparts(mfilename('fullpath')); old=pwd; cleanup=onCleanup(@()cd(old));
if ~isfolder(outputDir), mkdir(outputDir); end
cd(outputDir); addpath(root); addpath(outputDir);
compiler=fullfile(root,'..','toolchains','mingw64');
if isfile(fullfile(compiler,'bin','gcc.exe'))
    setenv('MINGW_ROOT_PATH',compiler);
    setenv('MW_MINGW64_LOC',compiler);
    mex('-setup','C');
    mex('-setup','C++');
end
r=struct('mex',false,'golden_vectors',false,'legacy_wrappers',false,'errors',{{}});
try
    mex(['-I' root],fullfile(root,'hil_codec_mex.c'),'-output','hil_codec_mex');
    r.mex=true;
    v=jsondecode(fileread(fullfile(root,'..','config','golden_vectors.json')));
    for k=1:numel(v.vectors)
        b=uint8(sscanf(v.vectors(k).hex,'%2x'));
        [code,again]=hil_codec_mex(b);
        assert(code==0&&isequal(b,again));
        b(101)=bitxor(b(101),uint8(1));assert(hil_codec_mex(b)==3);
    end
    r.golden_vectors=true;
catch ME
    r.errors{end+1}=getReport(ME,'extended','hyperlinks','off');
end
try
    names={'plant','guard','timing'};
    definitions=[];
    for k=1:3
        d=legacy_code('initialize');
        d.Options.language='C++';
        d.SFunctionName=['hil_' names{k} '_sfun'];
        d.SourceFiles={'hil_runtime.c'};d.HeaderFiles={'hil_runtime.h','hil_icd.h','hil_runtime_config.h'};
        d.SrcPaths={root};d.IncPaths={root};d.SampleTime=[.01 0];
        if k==1
            d.InitializeConditionsFcnSpec='void hil_plant_init(void)';
            d.OutputFcnSpec='void hil_plant_step(uint8 u1[168], double u2, double u3[10], uint8 y1[168], uint8 y2[168], double y3[20])';
        elseif k==2
            d.InitializeConditionsFcnSpec='void hil_guard_init(void)';
            d.OutputFcnSpec='void hil_guard_step(uint8 u1[168], double u2, uint8 u3[168], double u4, uint8 u5[32], double u6[4], uint8 y1[168], uint8 y2[168], double y3[16])';
        else
            d.InitializeConditionsFcnSpec='void hil_timing_init(void)';
            d.OutputFcnSpec='void hil_timing_step(double u1, uint32 u2, double u3[4], uint8 y1[168])';
        end
        legacy_code('sfcn_cmex_generate',d);
        legacy_code('compile',d);
        legacy_code('sfcn_tlc_generate',d);
        definitions=[definitions,d];
        save([d.SFunctionName '_definition.mat'],'d');
    end
    legacy_code('rtwmakecfg_generate',definitions);
    r.legacy_wrappers=true;
catch ME
    r.errors{end+1}=getReport(ME,'extended','hyperlinks','off');
end
load_system('slrealtimeiplib');
blocks=find_system('slrealtimeiplib','LookUnderMasks','all','FollowLinks','on','RegExp','on','Name','UDP Send|UDP Receive');
r.udp_blocks=blocks;
for k=1:numel(blocks)
    key=matlab.lang.makeValidName(get_param(blocks{k},'Name'));
    r.udp_parameters.(key)=get_param(blocks{k},'DialogParameters');
end
fid=fopen(fullfile(outputDir,'build_local.json'),'w','n','UTF-8');fprintf(fid,'%s',jsonencode(r));fclose(fid);
disp(jsonencode(r));assert(r.mex&&r.golden_vectors&&r.legacy_wrappers,'Local compilation failure');
end
