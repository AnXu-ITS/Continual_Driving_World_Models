function compile_applications(buildDir)
% Local application build only. Does not connect or deploy to any target.
root=fileparts(mfilename('fullpath'));old=pwd;cleanup=onCleanup(@()cd(old));
cd(buildDir);addpath(root);addpath(buildDir);
setenv('MW_MINGW64_LOC',fullfile(root,'..','toolchains','mingw64'));
create_models(buildDir);
r=struct('target_platform','QNX R2024b, from live target getSTFName','applications',{{}},'errors',{{}});
for role={'single','plant','guard'}
    model=['hil_dev_' role{1}];
    try
        load_system(fullfile(buildDir,[model '.slx']));
        set_param(model,'SystemTargetFile','speedgoat.tlc','GenerateReport','off');
        save_system(model);
        slbuild(model);
        r.applications{end+1}=model;
        close_system(model,0);
    catch ME
        r.errors{end+1}=struct('model',model,'error',getReport(ME,'extended','hyperlinks','off'));
        if bdIsLoaded(model),close_system(model,0);end
    end
end
fid=fopen(fullfile(buildDir,'compile_applications.json'),'w','n','UTF-8');fprintf(fid,'%s',jsonencode(r));fclose(fid);
disp(jsonencode(r));
assert(numel(r.applications)==3,'One or more development application builds failed');
end
