function live_session(sessionDir)
% Keep distinct Target objects behind interface-bound management proxies.
% Accept only finite development/preformal requests. Never formal execution.
root=fileparts(mfilename('fullpath'));buildDir=fullfile(root,'..','build');old=pwd;
cd(buildDir);workCleanup=onCleanup(@()cd(old));addpath(root);addpath(buildDir);
tgs=slrealtime.Targets;stamp=datestr(now,'yyyymmdd_HHMMSS');roles={'plant','guard'};
names={['HILSessionPlant_' stamp],['HILSessionGuard_' stamp]};targets=cell(1,2);
r=struct('formal_started',false,'writing_authorized',false,'targets',{{}},'errors',{{}});
for index=1:2
    addTarget(tgs,names{index});targets{index}=slrealtime(names{index});
    targets{index}.TargetSettings.address=sprintf('127.0.0.%d',50+4*(index-1));
end
cleanup=onCleanup(@()closeSession(targets,tgs,names));
try
    for index=1:2
        tg=targets{index};timer=tic;connect(tg);
        info=struct('role',roles{index},'connect_s',toc(timer),...
            'state',snapshot(tg),'applications',{getInstalledApplications(tg)},...
            'startup',evalc('disp(getStartupApp(tg))'),'version',evalc('disp(getVersion(tg))'));
        io=speedgoat.getIoInterfaces('TargetObject',tg,'Advanced',true);info.io=table2struct(io);
        [free,total,used]=speedgoat.getMemoryInfo('TargetObject',tg);info.memory=struct('free',free,'total',total,'percent_used',used);
        if isRunning(tg)||isLoaded(tg),error('HIL:occupied','Existing application, no replacement');end
        r.targets{end+1}=info;
    end
    writeJson(fullfile(sessionDir,'inventory.json'),r);
    writeText(fullfile(sessionDir,'session_ready.txt'),'ready');
    processed={};timer=tic;
    while toc(timer)<7000 && ~isfile(fullfile(sessionDir,'session_stop.txt'))
        requests=dir(fullfile(sessionDir,'requests','*.json'));
        for request=requests'
            if any(strcmp(processed,request.name)),continue;end
            config=jsondecode(fileread(fullfile(request.folder,request.name)));
            assert(any(strcmp(config.phase,{'development','preformal'}))&&~config.formal_started,'Formal execution forbidden');
            result=executeEpisode(targets,config,buildDir);
            writeJson(fullfile(config.output_dir,'dual_target_result.json'),result);
            processed{end+1}=request.name;
        end
        pause(.1);
    end
catch ME
    r.errors{end+1}=getReport(ME,'extended','hyperlinks','off');
    writeJson(fullfile(sessionDir,'session_error.json'),r);
end
for index=1:2
    try
        tg=targets{index};r.targets{index}.after_state=snapshot(tg);
        r.targets{index}.applications_after=getInstalledApplications(tg);
        r.targets{index}.startup_after=evalc('disp(getStartupApp(tg))');
    catch ME,r.errors{end+1}=ME.message;end
end
writeJson(fullfile(sessionDir,'session_final.json'),r);
end

function result=executeEpisode(targets,config,buildDir)
result=struct('phase',config.phase,'run_id',config.run_id,'formal_started',false,'success',false,'errors',{{}},'targets',{{}});
try
    assert(config.episode_ticks<=3000,'Finite preformal episode limit');
    apps={'hil_dev_plant','hil_dev_guard'};timer=tic;
    for index=1:2
        tg=targets{index};assert(~isRunning(tg)&&~isLoaded(tg),'Target not idle between episodes');
        load(tg,fullfile(buildDir,[apps{index} '.mldatx']));
        if index==1
            p=config.initial;
            setparam(tg,'','hil_plant_parameters',[config.run_id config.regime_code p.x p.v p.gap_trail p.v_trail p.gap_lead p.v_lead config.episode_ticks 1]);
        else
            hash=uint8(sscanf(config.model_hash,'%2x'));hash=hash(:);
            setparam(tg,'','hil_approved_hash',hash);setparam(tg,'','hil_guard_parameters',[config.run_id 0 0 0]);
        end
        setparam(tg,'','hil_timing_parameters',[config.run_id index .01 0]);
    end
    result.load_and_tune_s=toc(timer);
    start(targets{2});start(targets{1});
    writeText(fullfile(config.output_dir,'targets_started.txt'),'both started');timer=tic;
    observations={};
    while toc(timer)<35
        pause(.1);
        record=struct('host_elapsed_s',toc(timer),'plant',snapshot(targets{1}),'guard',snapshot(targets{2}));
        observations{end+1}=record;
        if isfile(fullfile(config.output_dir,'host_complete.json')),break;end
    end
    result.wall_s=toc(timer);result.status_samples=observations;
    result.host_completed=isfile(fullfile(config.output_dir,'host_complete.json'));
    for index=1:2
        tg=targets{index};result.targets{index}=snapshot(tg);
        if strcmp(tg.ModelStatus.Application,apps{index}),stop(tg);end
        result.targets{index}.after_stop=snapshot(tg);
    end
    result.success=result.host_completed && all(cellfun(@(x)isempty(x.error),result.targets));
catch ME
    result.errors{end+1}=getReport(ME,'extended','hyperlinks','off');
    for index=1:2
        try
            app=targets{index}.ModelStatus.Application;
            if any(strcmp(app,{'hil_dev_plant','hil_dev_guard'})),stop(targets{index});end
        catch cleanupError,result.errors{end+1}=cleanupError.message;end
    end
end
end

function r=snapshot(tg)
m=tg.ModelStatus;
r=struct('target_state',evalc('disp(tg.TargetStatus)'),'running',isRunning(tg),'loaded',isLoaded(tg),...
    'application',char(m.Application),'state',char(string(m.State)),'error',char(m.Error),...
    'execution_s',m.ExecTime,'tet_info',m.TETInfo);
end
function closeSession(targets,tgs,names)
for index=1:2
    try
        tg=targets{index};app=tg.ModelStatus.Application;
        if any(strcmp(app,{'hil_dev_plant','hil_dev_guard'})),stop(tg);end
        disconnect(tg);removeTarget(tgs,names{index});
    catch
    end
end
end
function writeJson(path,data)
fid=fopen(path,'w','n','UTF-8');fprintf(fid,'%s',jsonencode(data));fclose(fid);
end
function writeText(path,value)
fid=fopen(path,'w');fprintf(fid,'%s',value);fclose(fid);
end
