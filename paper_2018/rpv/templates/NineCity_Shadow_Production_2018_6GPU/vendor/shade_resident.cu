// Exact binary rounded-shift SHADE; no fast math, no device/host scalar loops.
struct Shift { int dx; int dy; float threshold; float inverse; };
struct Job { int first; int count; int date_index; unsigned int bit; float hb; float peak; };
static_assert(sizeof(Shift)==16,"Shift ABI");
static_assert(sizeof(Job)==24,"Job ABI");

extern "C" __global__ void shade_pack(
    const float* surface, const Job* jobs, const Shift* shifts,
    unsigned int* packed,
    int height, int width, int receiver_row, int receiver_col,
    int receiver_height, int receiver_width,
    int global_row, int global_col,
    int output_row, int output_col, int output_height, int output_width, int pack_shadow)
{
    const unsigned long long p=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned long long pixels=(unsigned long long)receiver_height*receiver_width;
    if(p>=pixels)return;
    const Job job=jobs[blockIdx.y];
    const int r=receiver_row+(int)(p/receiver_width);
    const int c=receiver_col+(int)(p%receiver_width);
    const float receiver=surface[(unsigned long long)r*width+c];
    float best=0.0f;
    bool shadow=false;
    for(int n=0;n<job.count;++n){
        const Shift s=shifts[job.first+n];
        const int sr=r+s.dy,sc=c+s.dx;
        if(sr<0 || sr>=height || sc<0 || sc>=width)continue;
        const float value=surface[(unsigned long long)sr*width+sc];
        if(value>s.threshold){
            const float gap=__fsub_rn(job.peak,value);
            const float candidate=__fsub_rn(s.inverse,gap);
            if(candidate>best)best=candidate;
            if(__fsub_rn(best,job.hb)>receiver){shadow=true;break;}
        }
    }
    const bool sunlit=(!shadow && __fsub_rn(best,job.hb)<=receiver);
    if(pack_shadow ? !sunlit : sunlit){
        const int out_r=global_row+(r-receiver_row)-output_row;
        const int out_c=global_col+(c-receiver_col)-output_col;
        const unsigned long long out_p=((unsigned long long)job.date_index*output_height+out_r)*output_width+out_c;
        atomicOr(packed+out_p,job.bit);
    }
}
