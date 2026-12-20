#include <bits/stdc++.h>
using namespace std;
struct Item {int i,c,r,l;};
struct Event {int i,c,r,l,u,t,e;};
struct Row {int q,i,total,hit; float x[34];};
using Key=pair<int,int>;
struct Ui {
    int rank=9999, fav=3000000, view=3000000, dwell=-1, longest=-1;
    int sessions=0, prev=-1, after=0, recent=0, day=0, lastType=-1, messages=-1;
    int views=0;
};
struct Trend {int hour=0,six=0,contacts=0,favs=0,lastContact=3000000;};
using Features=array<float,22>;
map<int,unordered_map<int,vector<Row>>> pools;
map<int,ofstream> output;
int serial=0,worker;
bool early=false;

template<class T> vector<T> readfile(string name){
    ifstream f(name+".bin",ios::binary|ios::ate);
    assert(f && f.tellg()%sizeof(T)==0);
    vector<T> a(f.tellg()/sizeof(T));
    f.seekg(0); f.read((char*)a.data(),a.size()*sizeof(T)); return a;
}

void build(vector<Event>& h,vector<Item>& cat,vector<Event> q,int d){
    int cut=-86400*d;
    unordered_map<int,int> loc;
    unordered_map<int,vector<Event>> hist;
    unordered_map<int,set<int>> future;
    if(!d) for(auto x:cat) loc[x.i]=x.l;
    for(auto x:h){
        if(x.t>=cut){
            if(d && x.t<cut+86400 && x.e==2) future[x.u].insert(x.i);
        } else if(d) loc[x.i]=x.l;
    }
    // Mirror the original anchor order to preserve historical query IDs.
    if(d){
        set<Key> seen;
        for(auto it=h.rbegin();it!=h.rend();++it){
            auto x=*it;
            if(x.t<cut-21600) break;
            if(x.t<cut && !x.e && future.count(x.u) && seen.emplace(x.u,x.i).second)
                q.push_back(x);
        }
    }
    if(q.empty()) return;
    unordered_map<int,Trend> stats;
    for(auto x:q) hist[x.u];
    for(auto y:h){
        if(y.t>=cut) break;
        if(hist.count(y.u)) hist[y.u].push_back(y);
        int age=cut-y.t;
        auto& s=stats[y.i];
        s.hour+=age<=3600;
        s.six+=age<=21600;
        s.contacts+=age<=86400 && y.e==2;
        s.favs+=age<=86400 && y.e==1;
        if(y.e==2) s.lastContact=age;
    }
    for(auto x:q){
        auto& events=hist[x.u];
        set<int> blocked{x.i};
        for(auto y:events) if(y.e==2) blocked.insert(y.i);
        set<int> truth;
        for(int i:future[x.u]) if(loc.count(i)&&!blocked.count(i)) truth.insert(i);
        if(d && truth.empty()) continue;
        int rid=d?++serial+(d*4+worker)*10000000:x.e;
        if(early && d==1) continue; // Count these IDs but do not load this fold.
        auto& rows=pools.at(d).at(rid);
        unordered_map<int,Ui> ui;
        int session=0,next=cut,position=0,messages=0,lastLoc=0;
        for(auto it=events.rbegin();it!=events.rend();++it){
            auto y=*it;
            if(!position) lastLoc=y.l;
            int gap=next-y.t;
            if(position && gap>1800) ++session;
            auto& u=ui[y.i];
            if(u.prev!=session){u.sessions++;u.prev=session;}
            if(u.lastType==-1){
                u.rank=position;u.lastType=y.e;u.messages=messages;
            }
            if(y.e==1 && u.fav==3000000){u.fav=cut-y.t;u.after=u.views;}
            if(!y.e){
                // Time to next observed event is only a proxy for attention.
                if(!u.views){
                    u.view=cut-y.t;
                    if(position && gap<=1800) u.dwell=gap;
                }
                if(position && gap<=1800) u.longest=max(u.longest,gap);
                u.views++;
            }
            u.recent+=session==0;
            u.day+=cut-y.t<=86400;
            messages+=y.e==2;
            next=y.t;position++;
        }
        for(auto& r:rows){
            assert(r.total==int(truth.size()) && r.hit==int(truth.count(r.i)));
            assert(r.x[23]==float(cut-x.t) && r.x[22]==float(events.size()));
            auto& u=ui[r.i]; auto& s=stats[r.i];
            assert(r.x[0]==u.views);
            float day=r.x[9];
            Features f={float(u.rank),float(u.fav),float(u.view),float(u.dwell),
                float(u.longest),float(u.sessions),float(u.after),float(u.recent),
                float(u.day),float(u.lastType),float(u.messages),
                float(u.view<cut-x.t),float(u.rank==0),float(loc[r.i]==lastLoc),
                float(s.hour),float(s.six),float(s.contacts),float(s.favs),
                float(s.lastContact),s.six/(day+1), (s.contacts+.2f)/(day+4),
                float(u.view<3000000?u.view-(cut-events.back().t):3000000)};
            output[d].write((char*)&rid,4);
            output[d].write((char*)&r.i,4);
            output[d].write((char*)f.data(),sizeof(f));
        }
    }
}
int main(int argc,char** argv){
    // Historical request IDs depend on a fixed scan order across cutoffs.
    const string mode = argc>3 ? argv[3] : "test";
    vector<int> days{0};
    if(mode=="index" || mode=="sequence") days={2,3,1,0};
    if(mode=="older" || mode=="older_sequence") days={6,5,4};
    if(mode=="early_sequence") days={2,3,1};
    int start=atoi(argv[1]),step=atoi(argv[2]);
    worker=start;
    early=mode=="early_sequence";
    for(int d:days){
        if(early && d==1) continue;
        output[d].open(string(early?"earlyseq":"seq")+to_string(d)+"_"+to_string(start)+".bin",ios::binary);
        for(auto& r:readfile<Row>(string(early?"early":"tuned")+to_string(d))){
            if((d && (r.q/10000000)%4==worker) || !d)
                pools[d][r.q].push_back(r);
        }
    }
    auto queries=readfile<Event>("q");
    for(int k=start;k<64;k+=step){
        map<Key,vector<Item>> cats;
        map<Key,vector<Event>> history,requests;
        for(auto x:readfile<Item>("catalog"+to_string(k))) cats[{x.c,x.r}].push_back(x);
        for(auto x:readfile<Event>("history"+to_string(k))) history[{x.c,x.r}].push_back(x);
        for(auto x:queries) if(((x.c^x.r)&63)==k) requests[{x.c,x.r}].push_back(x);
        for(auto& [key,v]:requests) history[key];
        for(auto& [key,h]:history){
            stable_sort(h.begin(),h.end(),[](auto a,auto b){return a.t<b.t;});
            for(int d:days) build(h,cats[key],d?vector<Event>{}:requests[key],d);
        }
        cerr<<k<<" "<<serial<<endl;
    }
}
