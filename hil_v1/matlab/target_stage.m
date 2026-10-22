function target_stage(outputDir,role,action,configPath)
% Only named HIL development apps. Host orchestrator selects isolated route.
config=jsondecode(fileread(configPath));assert(any(strcmp(config.phase,{'development','preformal'})));
assert(~config.formal_started,'Formal execution is disabled');
root=fileparts(mfilename('fullpath'));buildDir=fullfile(root,'..','build');
old=pwd;cd(buildDir);workCleanup=onCleanup(@()cd(old));addpath(root);addpath(buildDir);
app=['hil_dev_' role];
name=['HIL_' role '_' datestr(now,'yyyymmdd_HHMMSS')];tgs=slrealtime.Targets;
addTarget(tgs,name);targetCleanup=onCleanup(@()removeTarget(tgs,name));
tg=slrealtime(name);tg.TargetSettings.address='192.168.7.5';
r=struct('role',role,'action',action,'phase',config.phase,'formal_started',false,'success',false,'errors',{{}});
try
    timer=tic;connect(tg);r.connect_s=toc(timer);r.before=statusSnapshot(tg);
    if strcmp(action,'start')
        r.applications_before=getInstalledApplications(tg);r.startup_before=evalc('disp(getStartupApp(tg))');
        if isRunning(tg)||isLoaded(tg),error('HIL:occupied','Existing loaded/running app: refuse to overwrite');end
        timer=tic;load(tg,fullfile(buildDir,[app '.mldatx']));r.load_s=toc(timer);
        appInfo=slrealtime.Application(fullfile(buildDir,[app '.mldatx']));
        r.parameters=appInfo.getParameters();
        if strcmp(role,'plant')
            initial=config.initial;
            setparam(tg,'','hil_plant_parameters',[config.run_id config.regime_code initial.x initial.v initial.gap_trail initial.v_trail initial.gap_lead initial.v_lead config.episode_ticks 1]);
        else
            hash=uint8(sscanf(config.model_hash,'%2x'));hash=hash(:);
            setparam(tg,'','hil_approved_hash',hash);
            setparam(tg,'','hil_guard_parameters',[config.run_id 0 0 0]);
        end
        if config.enable_profiler
            startProfiler(tg);r.profiling=true;
        end
        timer=tic;start(tg);r.start_s=toc(timer);r.after_start=statusSnapshot(tg);r.success=isRunning(tg);
    elseif strcmp(action,'stop')
        model=tg.ModelStatus;
        if ~strcmp(model.Application,app),error('HIL:not_owned','Refuse to stop another application');end
        r.final_model=statusSnapshot(tg);
        if config.enable_profiler
            try
                stopProfiler(tg);
                profile=getProfilerData(tg);
                save(fullfile(outputDir,[role '_profile.mat']),'profile');
                r.profiler_info=evalc('disp(profile)');r.profiler_saved=true;
            catch ME,r.errors{end+1}=struct('stage','profiling','message',ME.message);end
        end
        stop(tg);r.after_stop=statusSnapshot(tg);r.success=~isRunning(tg)&&~isLoaded(tg);
        r.applications_after=getInstalledApplications(tg);r.startup_after=evalc('disp(getStartupApp(tg))');
    else,error('HIL:action','Only start and stop own development apps');end
    timer=tic;disconnect(tg);r.disconnect_s=toc(timer);
catch ME
    r.errors{end+1}=struct('stage',action,'id',ME.identifier,'message',getReport(ME,'extended','hyperlinks','off'));
    try
        if strcmp(action,'start')&&strcmp(tg.ModelStatus.Application,app)
            stop(tg);r.failed_start_cleaned=true;
        end
    catch cleanupError,r.cleanup_error=cleanupError.message;end
    try,disconnect(tg);catch,end
end
fid=fopen(fullfile(outputDir,[role '_' action '.json']),'w','n','UTF-8');fprintf(fid,'%s',jsonencode(r));fclose(fid);
disp(jsonencode(r));assert(r.success,'Target stage failed; inspect retained evidence');
end

function r=statusSnapshot(tg)
m=tg.ModelStatus;
r=struct('target',evalc('disp(tg.TargetStatus)'),'running',isRunning(tg),'loaded',isLoaded(tg),...
    'application',char(m.Application),'state',char(string(m.State)),'error',char(m.Error),...
    'execution_s',m.ExecTime,'tet_info',m.TETInfo);
end
