#include <bits/stdc++.h>
using namespace std;
struct Item {int i,c,r,l;};
struct Event {int i,c,r,l,u,t,e;};
struct Stat {int v=0,f=0,m=0,day=0,last=3000000,first=0; double pop=0;};
struct Edge {double co=0,msg=0;};
using List=vector<int>;
using Key=pair<int,int>;
map<int,ofstream> out;
int serial=0;
#include "latent.h"
template<class T> vector<T> readfile(string name){
    ifstream f(name+".bin",ios::binary|ios::ate);
    assert(f && f.tellg()%sizeof(T)==0);
    vector<T> a(f.tellg()/sizeof(T));
    f.seekg(0); f.read((char*)a.data(),a.size()*sizeof(T)); return a;
}
void build(vector<Event>& h,vector<Item>& cat,vector<Event> q,int d){
    int cut=-86400*d;
    unordered_map<int,int> loc;
    unordered_map<int,Stat> st;
    unordered_map<int,vector<Event>> hist;
    unordered_map<int,set<int>> future;
    if(!d) for(auto x:cat) loc[x.i]=x.l;
    for(auto x:h){
        if(x.t>=cut){
            if(d && x.t<cut+86400 && x.e==2) future[x.u].insert(x.i);
            continue;
        }
        if(d) loc[x.i]=x.l;
        auto& s=st[x.i];
        int age=cut-x.t;
        s.v+=x.e==0; s.f+=x.e==1; s.m+=x.e==2;
        s.day+=age<=86400; s.last=min(s.last,age); s.first=max(s.first,age);
        s.pop+=(x.e==0?1:x.e==1?4:12)*exp(-age/172800.);
    }
    // Historical anchors are distinct views in the six hours before cutoff.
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
    for(auto x:q) hist[x.u];
    for(auto x:h) if(x.t<cut && hist.count(x.u)) hist[x.u].push_back(x);
    unordered_map<int,unordered_map<int,Edge>> graph;
    for(auto x:q){
        graph[x.i];
        auto& a=hist[x.u];
        for(int j=int(a.size())-1;j>=0 && j>=int(a.size())-6;j--) graph[a[j].i];
    }
    // Maintain a bounded list of prior views for each buyer.
    unordered_map<int,deque<Event>> recent;
    for(auto x:h){
        if(x.t>=cut) break;
        auto& a=recent[x.u];
        for(auto y:a){
            if(x.t-y.t>86400) break;
            if(x.i==y.i) continue;
            bool forward=graph.count(y.i), reverse=!x.e && graph.count(x.i);
            if(!forward && !reverse) continue;
            double w=exp((y.t-x.t)/10800.+(x.t-cut)/864000.);
            if(forward){
                auto& edge=graph[y.i][x.i];
                edge.co+=w*(x.e==1?3:1);
                if(x.e==2) edge.msg+=w;
            }
            if(reverse) graph[x.i][y.i].co+=w;
        }
        if(!x.e){a.push_front(x); if(a.size()>10) a.pop_back();}
    }
    recent.clear();
    List pop;
    unordered_map<int,List> local,neighbors;
    for(auto [i,l]:loc){pop.push_back(i); st[i];}
    sort(pop.begin(),pop.end(),[&](int a,int b){
        return make_pair(-st[a].pop,a)<make_pair(-st[b].pop,b);});
    for(int i:pop) local[loc[i]].push_back(i);
    Latent latent(h,cut,pop,st);
    for(auto& [a,g]:graph){
        vector<pair<double,int>> scores;
        for(auto [i,w]:g) if(loc.count(i))
            scores.emplace_back(-(w.co+6*w.msg)/sqrt(5+st[i].v),i);
        sort(scores.begin(),scores.end());
        for(auto [s,i]:scores) if(neighbors[a].size()<120) neighbors[a].push_back(i);
    }
    for(auto x:q){
        unordered_set<int> blocked;
        unordered_map<int,Stat> ui;
        unordered_map<int,int> geo;
        List personal,seeds;
        auto& events=hist[x.u];
        for(auto it=events.rbegin();it!=events.rend();++it){
            auto y=*it;
            if(y.e==2) blocked.insert(y.i);
            geo[y.l]++;
            if(!ui.count(y.i) && loc.count(y.i)){
                personal.push_back(y.i);
                if(y.i!=x.i && seeds.size()<3) seeds.push_back(y.i);
            }
            auto& s=ui[y.i];
            s.v+=!y.e; s.f+=y.e==1; s.last=min(s.last,cut-y.t); s.first=cut-y.t;
        }
        blocked.insert(x.i);
        set<int> truth;
        for(int i:future[x.u]) if(loc.count(i)&&!blocked.count(i)) truth.insert(i);
        if(d && truth.empty()) continue;
        unordered_map<int,array<float,2>> sim;
        auto [als,sg]=latent.retrieve(x,seeds,sim);
        unordered_map<int,array<float,7>> sources;
        unordered_map<int,double> fusion;
        int channel=0;
        auto add=[&](List& ids,int limit,double weight){
            int rank=0;
            for(int i:ids) if(!blocked.count(i)){
                sources[i][channel]+=1.f/(15+rank);
                fusion[i]+=weight/(15+rank);
                if(++rank==limit) break;
            }
        };
        add(pop,100,1);
        channel=1; add(local[x.l],70,1.3);
        channel=2; add(personal,100,3);
        channel=3;
        add(neighbors[x.i],110,2.4);
        channel=4;
        for(int j:seeds) add(neighbors[j],80,.7);
        channel=5; add(als,100,0);
        channel=6; add(sg,100,0);
        vector<pair<double,int>> pool;
        for(auto [i,s]:fusion) pool.emplace_back(-s,i);
        sort(pool.begin(),pool.end());
        int rid=d?++serial:x.e;
        int n=0;
        for(auto [score,i]:pool){

            Stat s=st[i],p=ui[i];
            Edge e=graph[x.i][i];
            double related=0,msg=0;
            for(int a:seeds){
                auto& g=graph[a];
                if(g.count(i)){related+=g[i].co;msg+=g[i].msg;}
            }
            int meta[]={rid,i,int(truth.size()),int(truth.count(i))};
            double features[]={double(p.v),double(p.f),double(p.last),double(p.first),
                double(s.v),double(s.f),double(s.m),double(s.last),double(s.first),
                double(s.day),s.pop,(s.m+1.)/(s.v+30),(s.f+1.)/(s.v+15),
                s.day/(1.+s.v+s.f+s.m),double(loc[i]==x.l),double(geo[loc[i]]),
                e.co,e.msg,e.co/sqrt(5+s.v),related,msg,-score,double(events.size()),
                double(cut-x.t),double(p.last-(cut-x.t))};
            float row[38];
            memcpy(row,meta,16);
            copy(features,features+25,row+4);
            copy(sources[i].begin(),sources[i].end(),row+29);
            row[36]=sim[i][0]; row[37]=sim[i][1];
            out[d].write((char*)row,sizeof(row));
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
    for(int d:days) out[d].open("union"+to_string(d)+"_"+to_string(start)+".bin",ios::binary);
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
