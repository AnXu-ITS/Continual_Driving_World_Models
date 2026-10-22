function inventory_target(interfaceIndex, outputDir)
% Read-only target session. Never load/start/stop/update/setipaddr/setStartupApp.
name=sprintf('HILReadOnly_%d_%s',interfaceIndex,datestr(now,'yyyymmdd_HHMMSS'));
tgs=slrealtime.Targets;
if any(strcmp(getTargetNames(tgs),name)), error('Temporary name collision'); end
addTarget(tgs,name);
cleanup=onCleanup(@()removeTarget(tgs,name));
tg=slrealtime(name);
tg.TargetSettings.address='192.168.7.5';
r=struct('interfaceIndex',interfaceIndex,'queried_address','192.168.7.5',...
    'connected',false,'target_mutations',{{}},'errors',{{}});
try
    connect(tg); r.connected=isConnected(tg);
    r.target_status=evalc('disp(tg.TargetStatus)');
    r.model_status=evalc('disp(tg.ModelStatus)');
    r.is_running=isRunning(tg); r.is_loaded=isLoaded(tg);
    for method={'getVersion','getInstalledApplications','getStartupApp','getLastApplication','getSTFName'}
        try
            r.(method{1})=evalc(['disp(' method{1} '(tg))']);
        catch ME
            r.errors{end+1}=struct('method',method{1},'id',ME.identifier,'message',ME.message);
        end
    end
    try
        io=speedgoat.getIoInterfaces('TargetObject',tg,'Advanced',true);
        r.io_interfaces_text=evalc('disp(io)');
        r.io_interfaces=table2struct(io);
    catch ME
        r.errors{end+1}=struct('method','speedgoat.getIoInterfaces','id',ME.identifier,'message',ME.message);
    end
    try
        [free,total,used]=speedgoat.getMemoryInfo('TargetObject',tg);
        r.memory=struct('free_bytes',free,'total_bytes',total,'percent_used',used);
    catch ME
        r.errors{end+1}=struct('method','speedgoat.getMemoryInfo','id',ME.identifier,'message',ME.message);
    end
    disconnect(tg);
catch ME
    r.errors{end+1}=struct('method','connect/status','id',ME.identifier,'message',ME.message);
    try, disconnect(tg); catch, end
end
fid=fopen(fullfile(outputDir,sprintf('target_%d.json',interfaceIndex)),'w','n','UTF-8');
fprintf(fid,'%s',jsonencode(r)); fclose(fid);
disp(jsonencode(r));
end
