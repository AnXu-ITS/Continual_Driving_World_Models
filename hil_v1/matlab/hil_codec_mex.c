#include "mex.h"
#include "hil_icd.h"
void mexFunction(int nlhs,mxArray *plhs[],int nrhs,const mxArray *prhs[]){
  HilPacket p;int code;uint8_t *out;
  if(nrhs!=1||!mxIsUint8(prhs[0]))mexErrMsgIdAndTxt("HIL:input","uint8 packet required");
  code=hil_decode((const uint8_t*)mxGetData(prhs[0]),(int)mxGetNumberOfElements(prhs[0]),&p);
  plhs[0]=mxCreateDoubleScalar(code);
  if(nlhs>1){plhs[1]=mxCreateNumericMatrix(168,1,mxUINT8_CLASS,mxREAL);out=(uint8_t*)mxGetData(plhs[1]);if(!code)hil_encode(&p,out);else memset(out,0,168);}
}
