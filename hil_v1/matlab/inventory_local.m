function inventory_local(outputDir)
if ~isfolder(outputDir), mkdir(outputDir); end
r = struct('release',version('-release'),'version',version,'products',ver);
r.slrt_license = license('test','xPC_Target');
r.simulink_coder_license = license('test','Real-Time_Workshop');
r.matlab_coder_license = license('test','MATLAB_Coder');
r.sg_class = which('sg.mw.TargetImplQnx');
r.sg_version = evalc('speedgoat.version');
r.target_methods = methods('slrealtime.Target');
r.target_properties = properties('slrealtime.Target');
r.getPCIInfo_help = help('slrealtime.Target.getPCIInfo');
r.getVersion_help = help('slrealtime.Target.getVersion');
r.udp_libraries = {};
for lib = {'slrealtimeiplib','slrealtimelib','slrealtimeutilitieslib'}
    try
        load_system(lib{1});
        blocks=find_system(lib{1},'LookUnderMasks','all','FollowLinks','on','RegExp','on','Name','UDP|Byte Pack|Byte Unpack');
        r.udp_libraries=[r.udp_libraries;blocks(:)];
        for b=blocks(:)'
            key=matlab.lang.makeValidName(get_param(b{1},'Name'));
            r.block_parameters.(key)=get_param(b{1},'DialogParameters');
        end
    catch ME
        r.([lib{1} '_error'])=ME.message;
    end
end
fid=fopen(fullfile(outputDir,'matlab_local.json'),'w','n','UTF-8');
fprintf(fid,'%s',jsonencode(r)); fclose(fid);
disp(r.sg_version); disp(r.target_methods); disp(r.udp_libraries);
end
