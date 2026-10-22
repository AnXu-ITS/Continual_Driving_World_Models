function run_single_target(outputDir)
% Authorized development-only virtual app, with preexisting-task safeguards.
% Target IP/firmware/startup configuration and prior applications are not changed.
root=fileparts(mfilename('fullpath'));buildDir=fullfile(root,'..','build');
old=pwd;cd(buildDir);workCleanup=onCleanup(@()cd(old));addpath(root);addpath(buildDir);
name=['HILDevSingle_' datestr(now,'yyyymmdd_HHMMSS')];tgs=slrealtime.Targets;
addTarget(tgs,name);targetCleanup=onCleanup(@()removeTarget(tgs,name));
tg=slrealtime(name);tg.TargetSettings.address='192.168.7.5';
r=struct('name',name,'application','hil_dev_single','phase','development',...
    'formal_started',false,'writing_authorized',false,'loaded_by_this_run',false,'completed',false,'errors',{{}});
try
    connect(tg);
    r.before_target_status=evalc('disp(tg.TargetStatus)');
    r.before_model_status=evalc('disp(tg.ModelStatus)');
    r.before_applications=getInstalledApplications(tg);
    r.startup_before=evalc('disp(getStartupApp(tg))');
    if isRunning(tg)||isLoaded(tg),error('HIL:occupied','Target has an existing loaded/running application; refusing to replace it.');end
    app=slrealtime.Application(fullfile(buildDir,'hil_dev_single.mldatx'));
    r.application_methods=methods(app);
    try,r.application_parameters=evalc('disp(app.getParameters())');catch ME,r.parameter_introspection=ME.message;end
    load(tg,fullfile(buildDir,'hil_dev_single.mldatx'));r.loaded_by_this_run=true;
    r.loaded_status=evalc('disp(tg.ModelStatus)');
    started=tic;start(tg);
    r.start_wallclock=char(datetime('now','TimeZone','Asia/Shanghai'));
    snapshots={};
    while toc(started)<18
        pause(.1);
        snapshots{end+1}=struct('host_elapsed_s',toc(started),'model_status',evalc('disp(tg.ModelStatus)'));
        if ~isRunning(tg)&&toc(started)>1,break;end
    end
    r.host_wall_s=toc(started);r.snapshots=snapshots;
    r.final_model_status=evalc('disp(tg.ModelStatus)');
    final=tg.ModelStatus;
    r.final_model=struct('state',char(string(final.State)),'application',char(final.Application),...
        'execution_s',final.ExecTime,'tet_info',final.TETInfo);
    r.completed=~isRunning(tg);
    try
        r.profiler_status=evalc('disp(tg.ProfilerStatus)');
        r.profiler=evalc('disp(getProfilerData(tg))');
    catch ME,r.errors{end+1}=struct('stage','profiler_read','message',ME.message);end
catch ME
    r.errors{end+1}=struct('stage','run','id',ME.identifier,'message',getReport(ME,'extended','hyperlinks','off'));
end
try
    if r.loaded_by_this_run && strcmp(tg.ModelStatus.Application,'hil_dev_single')
        stop(tg); % Only this task's named virtual app is stopped/unloaded.
    end
    r.after_applications=getInstalledApplications(tg);
    r.startup_after=evalc('disp(getStartupApp(tg))');
    r.after_target_status=evalc('disp(tg.TargetStatus)');
    disconnect(tg);
catch ME,r.errors{end+1}=struct('stage','cleanup','message',ME.message);end
fid=fopen(fullfile(outputDir,'target_run.json'),'w','n','UTF-8');fprintf(fid,'%s',jsonencode(r));fclose(fid);
disp(jsonencode(r));
end
