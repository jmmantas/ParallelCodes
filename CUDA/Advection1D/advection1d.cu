/*
This CUDA C program is a 1D advection equation solver using finite differences. 

ParallelCodes Copyright (C) 2026 Jose Miguel Mantas Ruiz (jmmantas@ugr.es)

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/


#include <iostream>
#include <fstream>
#include <string.h>
#include <time.h>
#include <math.h>
#include <cmath>
#include <vector>

#include "matplotlibcpp.h" 


namespace plt = matplotlibcpp;


using namespace std;

#define index(i) i+1
// Blocksize
#define  BLOCKSIZE 256


//*************************************************
// Function for checking CUDA runtime API results
//*************************************************
inline cudaError_t checkCuda(cudaError_t result)
{
#if defined(DEBUG) || defined(_DEBUG)
  if (result != cudaSuccess) {
    fprintf(stderr, "CUDA Runtime Error: %s\n", cudaGetErrorString(result));
    assert(result == cudaSuccess);
  }
#endif
  return result;
}

//*************************************************
// GPU WARMUP KERNEL     
// ************************************************
__global__ void warm_up_gpu(){
  unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
  float i,j=1.0,k=2.0;
  i = j+k; 
  j+=i+float(tid);
}



//*************************************************
// CUDA VERSION OF THE FD UPDATE   (only global memory)   
// ************************************************
__global__ void FD_Kernel_Update(float * d_phi, 
                           float * d_phi_new, 
                           float cu, int n)
  { 
    int i=threadIdx.x+blockDim.x*blockIdx.x+1;
    
    const float phi_ip1 = d_phi[i+1];
    const float phi_im1 = d_phi[i-1];	     

     // Inner point update
    if (i<n+2)
      d_phi_new[i]=0.5*( (phi_ip1+phi_im1)-cu*(phi_ip1-phi_im1) );         

    // Boundary Conditions
    if (i==1)    d_phi_new[0]=d_phi_new[1];
    if (i==n+1)  d_phi_new[n+2]=d_phi_new[n+1];


  }



//*************************************************
// CUDA VERSION OF THE FD UPDATE (using shared memory)   
// ************************************************
__global__ void FD_Kernel_Update_ShMem(float * d_phi, 
                           float * d_phi_new, 
                           float cu, int n)
  { 
    int li=threadIdx.x+1;   //local index in shared memory vector
    int gi=   blockDim.x*blockIdx.x+threadIdx.x+1; // global memory index
    int lstart=0;   
    int lend=BLOCKSIZE+1;
    __shared__ float s_phi[BLOCKSIZE + 2];  //shared mem. vector
    float result;

   // Load Tile in shared memory  
    if (gi<n+2) s_phi[li]=d_phi[gi];  

   if (threadIdx.x == 0) // First Thread (in the current block) 
          s_phi[lstart]=d_phi[gi-1];

   if (threadIdx.x == BLOCKSIZE-1)  // Last Thread
	  if (gi>=n+1)  // Last Block   
	      s_phi[(n+2)%BLOCKSIZE]=d_phi[n+2];
	  else   
	      s_phi[lend]=d_phi[gi+1];


  __syncthreads();
       
   if (gi<n+2)
    {
     // Lax-Friedrichs Update
     result=0.5*((s_phi[li+1]+s_phi[li-1])
             -cu*(s_phi[li+1]-s_phi[li-1]));        
    d_phi_new[gi]=result;
    }
    
   // Boundary Conditions
    if (gi==1)  d_phi_new[0]=d_phi_new[1];
    if (gi==n+1)  d_phi_new[n+2]=d_phi_new[n+1];
    
  }




  
//*************************************************
// CPU VERSION OF THE FD UPDATE     
// ************************************************
void FD_Update(float * phi, float * phi_new, float cu, int n){

  float phi_ip1, phi_im1;    
  for(int i=0;i<=n;i++){
    phi_ip1 = phi[index(i+1)];
    phi_im1 = phi[index(i-1)];	
    // Lax-Friedrichs scheme
    phi_new[index(i)]=0.5*((phi_ip1+phi_im1)-cu*(phi_ip1-phi_im1));
  }  

  // Impose Boundary Conditions
  phi_new[index(-1)] =phi_new[index(0)];
  phi_new[index(n+1)]=phi_new[index(n)];
  
}



//******************************
//**** MAIN FUNCTION ***********
int main(int argc, char* argv[]) 
//******************************
{
  if (argc != 2) {
	  cerr << endl<<"Syntax: " << argv[0] << " <Number of points in X (10000-300000) >" << endl;
	return(-1);
	}	
  
  int n=atoi(argv[1]); 

  //******************************
  //Get GPU information
  int devID;
  cudaDeviceProp props;
  checkCuda(cudaGetDevice(&devID));
  checkCuda(cudaGetDeviceProperties(&props, devID));
  cout<<"****************************************************************************************"<<endl;
  cout<<"Using Device "<< devID<<": "<<props.name<<"  with CUDA Compute Capability "<<props.major<<"."<<props.minor<<endl;
  cout<<"****************************************************************************************"<<endl<<endl;
 
 cout<<"********************************************* Warming up GPU!!!"<<endl;
 // Warm up GPU
  warm_up_gpu<<<(n+BLOCKSIZE-1)/BLOCKSIZE, BLOCKSIZE>>>();

  
  // Domain size (periodic) 
  float l=10.0;
  // Spatial step
  float dx = l/n;
  // Advecting velocity
  float u=1.0;
  //Timestep size
  float dt=0.8*u*dx;
  float tend=3.0;
  // Courant number
  float cu = u*dt/dx;

  
  //Number of steps to take
  int nsteps = (int) ceil(tend/dt);
  
  cout <<"dx="<<dx<<"...  dt= "<<dt<<"...Courant= "<<cu<< endl;
  cout<<endl;
  cout<< "Number of time steps="<<nsteps<<endl;
  cout<<"****************************************************************************************"<<endl<<endl;
  

  
  //Mesh Definition    blockDim.x*blockIdx.x
  float * phi    =new float[n+3];
  float * phi_new=new float[n+3];
  float * phi_GPU=new float[n+3];
  float xx[n+1];

  for(int i=0;i<=n;i++)
        xx[i]=-5.0+i*dx; 
  
  // Initial values for phi--> Gaussian
  for(int i=0;i<=n;i++)
   {
   // Gaussian 
   phi[index(i)]= (1.0/(2.0*M_PI*0.16))*exp(-0.5*(pow((xx[i]-0.5),2)/0.01));
   }

  // Impose Boundary Conditions
  phi[index(-1)] =phi[index(0)];
  phi[index(n+1)]=phi[index(n)];

  

  //**************************
  // GPU phase  
  //**************************  

  cout<< "Starting CPU-GPU PHASE"<<endl;
  cout<<"........................................"<<endl;  
  
  int size=(n+3)*sizeof(float); 
  // Allocation in device mem. for d_phi
  float * d_phi=NULL;
  checkCuda(cudaMalloc((void **) &d_phi, size)); 
  // Allocation in device mem. for d_phi_new
  float * d_phi_new=NULL;
  checkCuda(cudaMalloc((void **) &d_phi_new, size));

  

  // Take initial time
  double  t1=clock();

  // Impose Boundary Conditions
  phi[index(-1)] =phi[index(0)];
  phi[index(n+1)]=phi[index(n)];

  // Copy phi values to device memory
  checkCuda(cudaMemcpy(d_phi,phi,size,cudaMemcpyHostToDevice));


  // *******************
  // Time Step Iteration
  // *******************
  for(int k=0;k<nsteps;k++){       
    int blocksPerGrid =(int) ceil((float)(n+1)/BLOCKSIZE);

    // ********* Kernel Launch ************************************
    FD_Kernel_Update<<<blocksPerGrid, BLOCKSIZE >>> (d_phi, d_phi_new, cu, n);
    // ************************************************************

    checkCuda(cudaGetLastError());
    swap(d_phi,d_phi_new); 
         	    
  }
  checkCuda(cudaMemcpy(phi_GPU, d_phi, size, cudaMemcpyDeviceToHost));

  double Tgpu=clock();
  Tgpu=(Tgpu-t1)/CLOCKS_PER_SEC;

  cout<< "Ending CPU-GPU PHASE"<<endl;

  checkCuda(cudaFree(d_phi));
  checkCuda(cudaFree(d_phi_new));


//**************************
// CPU phase  
//**************************    
cout<<"****************************************"<<endl<<endl;  

cout<< "Starting CPU-only PHASE"<<endl;
cout<<"........................................"<<endl;

double  t1cpu=clock();   

// Impose Boundary Conditions to phi (initially)
phi[index(-1)]  = phi[index(0)];
phi[index(n+1)] = phi[index(n)];
for(int k=0;k<nsteps;k++){ 
  FD_Update(phi, phi_new, cu, n);
  swap(phi,phi_new);
}
   
double Tcpu=clock();
Tcpu=(Tcpu-t1cpu)/CLOCKS_PER_SEC;

cout<< "Ending CPU-only PHASE"<<endl;

cout<<endl;

//**************************************
// CPU-GPU comparison and error checking 
//**************************************     

const float epsilon=1.0e-4;
int passed=1;
int i=0;
while (passed && i<n){
  double diff=fabs((double)phi_GPU[index(i)]-(double)phi[index(i)]);
  if (diff>epsilon) { 
    passed=0; 
    cout <<"HIGH ERROR IN POINT "<<i<< ":  "<<diff<<endl;}
    i++;
  } 
      
if (passed) 
  cout<<"PASSED TEST !!!"<<endl;   
else 
  cout<<"ERROR IN TEST !!!"<<endl;
     
    
cout<<endl; 

cout<< "CPU-GPU Time= "<<Tgpu<<endl<<endl;

cout<< "CPU Time= "<<Tcpu<<endl<<endl;

cout<< "Speedup (T_CPU/T_GPU)= "<<Tcpu/Tgpu<<endl<<endl;

 
vector<float> v_x(n+1, 0.0);
vector<float> vphi_0(n+1, 0.0);
vector<float> vphi_sol(n+1, 0.0);
vector<float> vphi_f(n+1, 0.0);
vector<float> vphi_f_GPU(n+1, 0.0);

float xx2[n+1];
// ***************************************
// ** Plotting results using matplotlibcpp
// ***************************************
for(int i=0;i<=n;i++){
  v_x[i]=xx[i];
  // Initial values for u--> Sin funtion 
  vphi_0[i] =  (1.0/(2.0*M_PI*0.16))*exp(-0.5*(pow((xx[i]-0.5),2)/0.01));
  xx2[i]=xx[i]-u*tend;
  //vphi_sol[i] =(1.0/(2.0*M_PI*0.16))*exp(-0.5*(pow((xx2[i]-0.5),2)/0.01));
  vphi_f[i] = phi[index(i)];
  vphi_f_GPU[i] = phi_GPU[index(i)];
  //cout<<"i= "<<i<<"  x= "<<v_x[i]<<"  u0= "<<vu_0[i]<<"  u_sol= "<<vu_sol[i]<<"  u_f_CPU= "<<vu_f[i]<<"  u_f_GPU= "<<vu_f_GPU[i]<<endl;
}       
 

plt::backend("Agg");   

plt::figure_size(800, 600);
plt::rcparams({{"legend.loc", "upper left"}});

// Graficar estado inicial y estado final
plt::plot(v_x, vphi_0, {{"label", "Initial value (t=0)"}});
plt::plot(v_x, vphi_f,{{"label", "CPU Final value (t=" + to_string(tend)+")"}});
plt::plot(v_x, vphi_f_GPU, {{"label", "GPU Final value (t=" + to_string(tend)+")"}});
//plt::plot(v_x, vphi_sol,     {{"label", "Solution (t=tend)"        }});


plt::title("Simple 1D Advection Simulation");
plt::xlabel("Position x");
plt::ylabel("u(x)");
plt::legend();
plt::grid(true);

// Guardar imagen y mostrar ventana
plt::save("./advection1d.pdf");
std::cout << "Image saved as 'advection1d.pdf'" << std::endl;


// Mostrar la ventana interactiva de Matplotlib
//plt::show();
  


free(phi);
free(phi_new);
free(phi_GPU);

 
return 0;
}

