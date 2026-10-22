/* Fixed-size, allocation-free plant and supervisor. Only virtual vehicle state. */
#include "hil_runtime.h"
#include "hil_icd.h"
#include "hil_runtime_config.h"
#include <math.h>
#include <string.h>

static double clamp(double x,double a,double b){return x<a?a:x>b?b:x;}
typedef struct {
  uint64_t tick,seq,last_seq,deadline,scenario_tick;
  double x,v,xt,vt,xl,vl,lane,intent,request,actual;
  int initialized,done,dwell,reason,regime,armed;
  uint8_t last_hash[32];
} Plant;
typedef struct {
  uint64_t tick,last_obs_seq,last_obs_tick,last_cmd_seq,last_cmd_obs_seq,last_cmd_obs_tick,obs_receive_tick,cmd_receive_tick,deadline;
  uint64_t obs_seqs[64],obs_ticks[64];
  int initialized,have_obs,active,armed,reason;
  double state[8],request,output;
} Supervisor;
static Plant plant;
static Supervisor guard;
static uint64_t timing_tick;
void hil_timing_init(void){timing_tick=0;}
void hil_timing_step(double tet,uint32_t overloads,const double par[4],uint8_t wire[168]){
  HilPacket packet;memset(&packet,0,sizeof(packet));timing_tick++;
  packet.type=HIL_TYPE_TIMING;packet.role=(uint16_t)par[1];packet.clock=packet.role==HIL_ROLE_PERFORMANCE?HIL_CLOCK_PLANT:HIL_CLOCK_GUARD;
  packet.run_id=(uint64_t)par[0];packet.seq=packet.tick=timing_tick;packet.ns=timing_tick*10000000ULL;packet.valid_mask=255;
  packet.payload[0]=tet;packet.payload[1]=overloads;packet.payload[2]=par[2];hil_encode(&packet,wire);
}
void hil_plant_init(void){memset(&plant,0,sizeof(plant));plant.reason=HIL_REASON_INIT;}
void hil_guard_init(void){memset(&guard,0,sizeof(guard));guard.armed=1;guard.reason=HIL_REASON_INIT;}
static void guard_fault(int reason){guard.active=0;guard.armed=0;guard.request=0;guard.reason=reason;}

void hil_plant_step(const uint8_t packet[168],double length,const double par[10],uint8_t obswire[168],uint8_t ackwire[168],double log[20]){
  HilPacket in,out,ack;int check,i;double at,al,request=-1.0;
  if(!plant.initialized){
    plant.initialized=1;plant.x=par[2];plant.v=par[3];plant.xt=plant.x-par[4];plant.vt=par[5];plant.xl=plant.x+par[6];plant.vl=par[7];plant.regime=(int)par[1];
  }
  if(length>0){
    check=hil_decode(packet,(int)length,&in);
    if(!check && (in.type!=HIL_TYPE_APPROVED_CMD||in.role!=HIL_ROLE_BASELINE||in.clock!=HIL_CLOCK_GUARD))check=HIL_REASON_ROLE;
    if(!check && in.run_id!=(uint64_t)par[0])check=HIL_REASON_RUN;
    if(!check && in.seq<=plant.last_seq)check=HIL_REASON_REPLAY;
    if(!check && (in.deadline<=plant.tick||in.deadline>plant.tick+5))check=HIL_REASON_EXPIRED;
    if(!check && (!isfinite(in.payload[0])||fabs(in.payload[0])>2.0))check=HIL_REASON_BOUNDS;
    if(!check){plant.request=in.payload[0];plant.last_seq=in.seq;plant.deadline=in.deadline;plant.reason=in.reason;memcpy(plant.last_hash,in.hash,32);if(!(in.flags&HIL_FLAG_FALLBACK))plant.armed=1;}
    else{plant.deadline=0;plant.reason=check;}
  }
  if(plant.tick<plant.deadline)request=plant.request;
  else {plant.reason=HIL_REASON_CMD_TIMEOUT;request=-1.0;}
  if(plant.armed || par[9]==0)plant.actual+=clamp(request-plant.actual,-.2,.2);else plant.actual=0;
  if(!plant.done && (plant.armed || par[9]==0)){
    plant.intent=(plant.lane<1 && plant.x-plant.xt>-10)?1:0;
    at=clamp(.5*(12.5-plant.vt)-((plant.regime==0)?2.0:.3)*plant.intent,-2.0,2.0);
    al=clamp(.3*(12.5-plant.vl),-2.0,2.0);
    plant.v=clamp(plant.v+plant.actual*.01,0,25);plant.x+=plant.v*.01;
    plant.vt=clamp(plant.vt+at*.01,0,25);plant.xt+=plant.vt*.01;
    plant.vl=clamp(plant.vl+al*.01,0,25);plant.xl+=plant.vl*.01;
    if(plant.x-plant.xt>=3 && plant.xl-plant.x>=3 && plant.intent && plant.v>=.6*plant.vt && plant.v<=1.5*plant.vt)plant.dwell++;else plant.dwell=0;
    if(plant.dwell>=100){plant.lane=1;plant.done=1;}
    plant.scenario_tick++;
    if(plant.xl-plant.x<=.5||plant.scenario_tick>=(uint64_t)par[8])plant.done=1;
  }
  plant.tick++;plant.seq++;
  memset(&out,0,sizeof(out));out.type=HIL_TYPE_OBS;out.role=HIL_ROLE_PERFORMANCE;out.clock=HIL_CLOCK_PLANT;out.run_id=(uint64_t)par[0];out.seq=plant.seq;out.obs_seq=plant.seq;out.tick=plant.tick;out.ns=plant.tick*10000000ULL;out.valid_mask=255;
  out.payload[0]=plant.x;out.payload[1]=plant.v;out.payload[2]=plant.lane;out.payload[3]=plant.x-plant.xt;out.payload[4]=plant.vt;out.payload[5]=plant.xl-plant.x;out.payload[6]=plant.vl;out.payload[7]=plant.intent;
  if(plant.done)out.flags=HIL_FLAG_TERMINATED;
  hil_encode(&out,obswire);
  memset(&ack,0,sizeof(ack));ack.type=HIL_TYPE_ACK;ack.role=HIL_ROLE_PERFORMANCE;ack.clock=HIL_CLOCK_PLANT;ack.run_id=out.run_id;ack.seq=plant.last_seq;ack.obs_seq=plant.seq;ack.tick=plant.tick;ack.ns=out.ns;ack.reason=plant.reason;ack.valid_mask=255;ack.flags=out.flags;
  memcpy(ack.hash,plant.last_hash,32);ack.payload[0]=request;ack.payload[1]=plant.actual;ack.payload[3]=plant.reason;ack.payload[5]=(double)plant.tick;hil_encode(&ack,ackwire);
  memset(log,0,20*sizeof(double));log[0]=(double)plant.tick;for(i=0;i<8;i++)log[i+1]=out.payload[i];log[9]=request;log[10]=plant.actual;log[11]=plant.reason;log[12]=plant.done;log[13]=(double)plant.last_seq;log[14]=plant.regime;
  log[15]=(plant.lane>=1)?1:((plant.xl-plant.x<=.5)?2:((plant.scenario_tick>=(uint64_t)par[8])?3:0));log[16]=(double)plant.scenario_tick;log[17]=plant.armed;
}

void hil_guard_step(const uint8_t obswire[168],double obs_length,const uint8_t cmdwire[168],double cmd_length,const uint8_t hash[32],const double par[4],uint8_t approvedwire[168],uint8_t ackwire[168],double log[16]){
  HilPacket p,out,ack;int check,i,index;uint64_t anchor=0;double desired;
  if(obs_length>0){
    check=hil_decode(obswire,(int)obs_length,&p);
    if(!check&&(p.type!=HIL_TYPE_OBS||p.role!=HIL_ROLE_PERFORMANCE||p.clock!=HIL_CLOCK_PLANT))check=HIL_REASON_ROLE;
    if(!check&&p.run_id!=(uint64_t)par[0])check=HIL_REASON_RUN;
    if(!check&&(p.seq<=guard.last_obs_seq||p.tick<=guard.last_obs_tick))check=HIL_REASON_REPLAY;
    if(!check&&p.valid_mask!=255)check=HIL_REASON_NONFINITE;
    if(!check)for(i=0;i<8;i++)if(!isfinite(p.payload[i]))check=HIL_REASON_NONFINITE;
    if(check)guard_fault(check);
    else{
      guard.have_obs=1;guard.last_obs_seq=p.seq;guard.last_obs_tick=p.tick;guard.obs_receive_tick=guard.tick;
      index=(int)(p.seq%64);guard.obs_seqs[index]=p.seq;guard.obs_ticks[index]=p.tick;
      memcpy(guard.state,p.payload,8*sizeof(double));
    }
  }
  if(cmd_length>0){
    check=hil_decode(cmdwire,(int)cmd_length,&p);
    if(!check&&(p.role!=HIL_ROLE_LAPTOP||p.clock!=HIL_CLOCK_HOST))check=HIL_REASON_ROLE;
    if(!check&&p.run_id!=(uint64_t)par[0])check=HIL_REASON_RUN;
    if(!check&&p.type==HIL_TYPE_HEARTBEAT){ /* No command lease renewal. */ }
    else {
      if(!check&&p.type!=HIL_TYPE_PROPOSED_CMD)check=HIL_REASON_TYPE;
      if(!check&&p.seq<=guard.last_cmd_seq)check=HIL_REASON_REPLAY;
      if(!check&&memcmp(p.hash,hash,32))check=HIL_REASON_VERSION;
      index=(int)(p.obs_seq%64);
      if(!check&&(!guard.have_obs||guard.obs_seqs[index]!=p.obs_seq))check=HIL_REASON_OBS_MISMATCH;
      if(!check){anchor=guard.obs_ticks[index];if(guard.tick-guard.obs_receive_tick>=HIL_OBS_TIMEOUT_TICKS)check=HIL_REASON_OBS_STALE;}
      if(!check&&(p.deadline<=anchor||p.deadline>anchor+HIL_HOLD_TICKS||guard.last_obs_tick>=p.deadline||guard.last_obs_tick-anchor>=HIL_ADMISSION_TICKS))check=HIL_REASON_EXPIRED;
      if(!check)for(i=0;i<8;i++)if(!isfinite(p.payload[i]))check=HIL_REASON_NONFINITE;
      if(!check&&fabs(p.payload[0])>2)check=HIL_REASON_BOUNDS;
      if(check)guard_fault(check);
      else if(guard.active||guard.armed){guard.active=1;guard.armed=0;guard.request=p.payload[0];guard.last_cmd_seq=p.seq;guard.last_cmd_obs_seq=p.obs_seq;guard.last_cmd_obs_tick=anchor;guard.cmd_receive_tick=guard.tick;guard.deadline=p.deadline;guard.reason=HIL_REASON_OK;}
    }
    if(check)guard_fault(check);
  }
  if(guard.active){
    if(guard.tick-guard.obs_receive_tick>=HIL_OBS_TIMEOUT_TICKS)guard_fault(HIL_REASON_OBS_STALE);
    else if(guard.tick-guard.cmd_receive_tick>=HIL_HOLD_TICKS)guard_fault(HIL_REASON_CMD_TIMEOUT);
    else if(guard.last_obs_tick>=guard.deadline)guard_fault(HIL_REASON_EXPIRED);
  }
  if(guard.active)desired=guard.request;
  else if(guard.have_obs&&guard.tick-guard.obs_receive_tick<HIL_OBS_TIMEOUT_TICKS)desired=(guard.state[2]>=1&&guard.state[5]<fmax(3.,guard.state[1]))?-2.0:-1.0;
  else desired=-1.0;
  guard.output+=clamp(desired-guard.output,-.2,.2);
  guard.tick++;
  memset(&out,0,sizeof(out));out.type=HIL_TYPE_APPROVED_CMD;out.role=HIL_ROLE_BASELINE;out.clock=HIL_CLOCK_GUARD;out.run_id=(uint64_t)par[0];out.seq=guard.tick;out.obs_seq=guard.last_obs_seq;out.tick=guard.tick;out.ns=guard.tick*10000000ULL;out.deadline=guard.last_obs_tick+5;out.valid_mask=255;out.reason=guard.reason;memcpy(out.hash,hash,32);out.payload[0]=guard.output;if(!guard.active)out.flags=HIL_FLAG_FALLBACK;
  hil_encode(&out,approvedwire);
  ack=out;ack.type=HIL_TYPE_ACK;ack.seq=guard.last_cmd_seq;ack.obs_seq=guard.last_cmd_obs_seq;ack.payload[0]=guard.request;ack.payload[1]=guard.output;ack.payload[2]=guard.active?1:0;ack.payload[3]=guard.reason;ack.payload[4]=(double)guard.tick;ack.payload[5]=(double)guard.last_obs_tick;ack.payload[6]=(double)(guard.last_obs_tick-guard.last_cmd_obs_tick);ack.payload[7]=(double)(guard.tick-1-guard.cmd_receive_tick);hil_encode(&ack,ackwire);
  memset(log,0,16*sizeof(double));log[0]=(double)guard.tick;log[1]=guard.request;log[2]=guard.output;log[3]=guard.active;log[4]=guard.reason;log[5]=(double)guard.last_obs_seq;log[6]=(double)guard.last_cmd_seq;log[7]=ack.payload[6];log[8]=ack.payload[7];log[9]=(double)guard.deadline;
}
