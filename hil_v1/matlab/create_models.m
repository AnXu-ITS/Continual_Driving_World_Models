function create_models(buildDir,hostAddress)
% New simulation-only models; no physical I/O blocks. No target interaction.
if nargin<2,hostAddress='192.168.7.2';end
root=fileparts(mfilename('fullpath'));addpath(root);addpath(buildDir);
load_system('simulink');load_system('slrealtimeiplib');load_system('slrealtimetgmanagement');
overload={'slrealtimetgmanagement/Overload Options'};
assert(~isempty(overload),'Installed SLRT Overload Options block missing');
legacyCheckpoint=fullfile(root,'..','..','research','Experiment','runs','preformal_toy_vnext_20260918_r2','checkpoints','41001','BAB','reservoir','M0.pt');
hash=localSHA256(legacyCheckpoint);
assignin('base','hil_approved_hash',hash);
assignin('base','hil_plant_parameters',[700101 0 0 11 -8 12.5 28 12.5 1000 1]);
assignin('base','hil_guard_parameters',[700101 0 0 0]);
assignin('base','hil_timing_parameters',[700101 1 .01 0]);
for role={'single','plant','guard'}
    roleHost=hostAddress;
    if strcmp(role{1},'guard'),roleHost='192.168.7.3';end
    model=['hil_dev_' role{1}];
    if bdIsLoaded(model),close_system(model,0);end
    new_system(model);set_param(model,'SolverType','Fixed-step','Solver','FixedStepDiscrete',...
        'FixedStep','0.01','StopTime','40','SaveTime','on','SaveOutput','on','ReturnWorkspaceOutputs','on');
    constant(model,'PacketLength','168',[70 360 140 390]);
    constant(model,'ApprovedHash','hil_approved_hash',[70 460 140 490],'uint8');
    constant(model,'GuardParameters','hil_guard_parameters',[70 510 140 540]);
    constant(model,'PlantParameters','hil_plant_parameters',[70 560 140 590]);
    constant(model,'TimingParameters','hil_timing_parameters',[980 80 1080 110]);
    constant(model,'TaskIdentifier','1',[980 160 1080 190]);
    add_block(overload{1},[model '/CPUOverload'],'startupDur','1','maxOverload','0','TETFlag','on','Position',[1100 150 1220 210]);
    add_line(model,'TaskIdentifier/1','CPUOverload/1');
    add_block('simulink/Signal Attributes/Data Type Conversion',[model '/TETDouble'],'OutDataTypeStr','double','Position',[1280 190 1340 220]);
    add_line(model,'CPUOverload/2','TETDouble/1');
    add_block('simulink/User-Defined Functions/S-Function',[model '/TimingPacket'],'FunctionName','hil_timing_sfun','Position',[1380 130 1510 220]);
    add_line(model,'TETDouble/1','TimingPacket/1');add_line(model,'CPUOverload/1','TimingPacket/2');add_line(model,'TimingParameters/1','TimingPacket/3');
    udpSend(model,'TimingToHost',roleHost,31008,[1580 130 1700 180]);
    add_line(model,'TimingPacket/1','TimingToHost/1');add_line(model,'PacketLength/1','TimingToHost/2');
    if ~strcmp(role{1},'guard')
        add_block('simulink/User-Defined Functions/S-Function',[model '/Plant'],...
            'FunctionName','hil_plant_sfun','Position',[460 140 600 230]);
        add_line(model,'PlantParameters/1','Plant/3');
        udpSend(model,'ObservationToHost',roleHost,31004,[760 100 910 150]);
        add_line(model,'Plant/1','ObservationToHost/1');add_line(model,'PacketLength/1','ObservationToHost/2');
        udpSend(model,'ExecutionToHost',roleHost,31006,[760 190 910 240]);
        add_line(model,'Plant/2','ExecutionToHost/1');add_line(model,'PacketLength/1','ExecutionToHost/2');
        add_block('simulink/Sinks/To Workspace',[model '/PlantLog'],'VariableName','plant_log',...
            'SaveFormat','Structure With Time','Position',[760 280 910 310]);
        add_line(model,'Plant/3','PlantLog/1');
    end
    if ~strcmp(role{1},'plant')
        udpReceive(model,'ProposedCommand',roleHost,31003,[80 80 240 140]);
        add_block('simulink/User-Defined Functions/S-Function',[model '/Supervisor'],...
            'FunctionName','hil_guard_sfun','Position',[460 370 600 450]);
        add_line(model,'ProposedCommand/1','Supervisor/3');add_line(model,'ProposedCommand/2','Supervisor/4');
        add_line(model,'ApprovedHash/1','Supervisor/5');add_line(model,'GuardParameters/1','Supervisor/6');
        udpSend(model,'GuardStatusToHost',roleHost,31005,[760 410 910 460]);
        add_line(model,'Supervisor/2','GuardStatusToHost/1');add_line(model,'PacketLength/1','GuardStatusToHost/2');
        add_block('simulink/Sinks/To Workspace',[model '/GuardLog'],'VariableName','guard_log',...
            'SaveFormat','Structure With Time','Position',[760 500 910 530]);
        add_line(model,'Supervisor/3','GuardLog/1');
    end
    if strcmp(role{1},'single')
        add_line(model,'Plant/1','Supervisor/1');add_line(model,'PacketLength/1','Supervisor/2');
        add_block('simulink/Discrete/Unit Delay',[model '/ApprovedDelay'],...
            'InitialCondition','uint8(zeros(168,1))','SampleTime','0.01','Position',[250 230 310 270]);
        add_line(model,'Supervisor/1','ApprovedDelay/1');add_line(model,'ApprovedDelay/1','Plant/1');
        add_line(model,'PacketLength/1','Plant/2');
    elseif strcmp(role{1},'plant')
        udpReceive(model,'ApprovedCommand',roleHost,31001,[80 80 240 140]);
        add_line(model,'ApprovedCommand/1','Plant/1');add_line(model,'ApprovedCommand/2','Plant/2');
    else
        udpReceive(model,'ObservationFromPlant',roleHost,31002,[80 220 240 280]);
        add_line(model,'ObservationFromPlant/1','Supervisor/1');add_line(model,'ObservationFromPlant/2','Supervisor/2');
        % Shared-host relay topology is a draft until both target endpoints are verified.
        udpSend(model,'ApprovedToRelay',roleHost,31007,[760 600 910 650]);
        add_line(model,'Supervisor/1','ApprovedToRelay/1');add_line(model,'PacketLength/1','ApprovedToRelay/2');
    end
    set_param(model,'SimulationCommand','update');
    save_system(model,fullfile(buildDir,[model '.slx']));
    close_system(model,0);
end
save(fullfile(buildDir,'development_parameters.mat'),'hash');
disp('Three simulation-only models created and diagram update passed.');
end

function constant(model,name,value,position,type)
if nargin<5,type='double';end
add_block('simulink/Sources/Constant',[model '/' name],'Value',value,'OutDataTypeStr',type,'Position',position);
end
function udpReceive(model,name,host,port,position)
add_block('slrealtimeiplib/UDP Receive',[model '/' name],'useHostTargetConn','on',...
    'localPort',num2str(port),'rcvWidth','168','rcvFmAny','off','fmAddress',host,...
    'sampleTime','0.01','enableMessage','off','Position',position);
end
function udpSend(model,name,host,port,position)
add_block('slrealtimeiplib/UDP Send',[model '/' name],'useHostTargetConn','on',...
    'toAddress',host,'toPort',num2str(port),'sampleTime','0.01','enableMessage','off','Position',position);
end
function hash=localSHA256(path)
md=java.security.MessageDigest.getInstance('SHA-256');
fid=fopen(path,'r');cleanup=onCleanup(@()fclose(fid));
md.update(fread(fid,Inf,'uint8=>uint8'));
hash=typecast(md.digest(),'uint8');hash=hash(:);
end
