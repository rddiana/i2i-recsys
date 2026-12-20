#include <bits/stdc++.h>
using namespace std;

struct Item { int item,cat,region,loc; };
struct Event { int item,cat,region,loc,user,time,type; };
struct Stats {
    int views=0,favs=0,msg=0,day=0,last=3000000,first=0;
    float popularity=0;
};
using List=vector<int>;
using Key=pair<int,int>;
using Scores=vector<pair<float,int>>; // negative score, item ID
#include "graph.hpp"
#include "als.hpp"

template<class T> vector<T> read_file(const string& path) {
    ifstream f(path+".bin",ios::binary|ios::ate);
    assert(f && f.tellg()%sizeof(T)==0);
    vector<T> data(f.tellg()/sizeof(T));
    f.seekg(0);
    f.read((char*)data.data(),data.size()*sizeof(T));
    return data;
}

struct Query {
    Event anchor;
    int id;
    set<int> blocked,truth;
};
int worker,serial=0;
string method;
map<int,ofstream> streams;
unordered_map<int,set<int>> prior;
template<class T> void write_value(ostream& f,const T& a){
    f.write(reinterpret_cast<const char*>(&a),sizeof(T));
}
void write_list(ostream& f,const set<int>& ids){
    write_value(f,int(ids.size()));
    for(int id:ids) write_value(f,id);
}

void segment(const vector<Event>& events,const vector<Item>& catalog,
             vector<Event> anchors,int d) {
    // All models see the same pre-cutoff catalog and eligible targets.
    const int cut=-86400*d;
    unordered_map<int,int> loc;
    unordered_map<int,Stats> stats;
    unordered_map<int,set<int>> future;
    if(!d) for(auto& a:catalog) loc[a.item]=a.loc;
    for(auto& e:events){
        if(e.time>=cut){
            if(d && e.time<cut+86400 && e.type==2) future[e.user].insert(e.item);
            continue;
        }
        if(d) loc[e.item]=e.loc;
        int age=cut-e.time;
        auto& s=stats[e.item];
        s.views+=e.type==0; s.favs+=e.type==1; s.msg+=e.type==2;
        s.day+=age<=86400; s.last=min(s.last,age); s.first=max(s.first,age);
        s.popularity+=(e.type==0?1:e.type==1?4:12)*expf(-age/172800.f);
    }
    if(d){
        set<Key> seen;
        for(auto it=events.rbegin();it!=events.rend();it++){
            auto e=*it;
            if(e.time<cut-21600) break;
            if(e.time<cut && !e.type && future.count(e.user) && seen.emplace(e.user,e.item).second)
                anchors.push_back(e);
        }
    }
    if(anchors.empty()) return;
    unordered_map<int,vector<Event>> histories;
    for(auto& a:anchors) histories[a.user];
    for(auto& e:events) if(e.time<cut && histories.count(e.user)) histories[e.user].push_back(e);
    vector<Query> queries;
    for(auto a:anchors){
        Query q{a,0,{},{}};
        if(!d) q.blocked=prior[a.user];
        q.blocked.insert(a.item);
        for(auto& e:histories[a.user]) if(e.type==2) q.blocked.insert(e.item);
        for(int i:future[a.user]) if(loc.count(i) && !q.blocked.count(i)) q.truth.insert(i);
        if(d && q.truth.empty()) continue;
        q.id=d?++serial+(4*d+worker)*10000000:a.type;
        queries.push_back(move(q));
    }
    if(queries.empty()) return;
    if(method=="profiles" || method=="old_profiles") {
        for(auto& q:queries){
            auto& history=histories[q.anchor.user];
            set<int> distinct;
            int views=0,repeats=0,favorites=0;
            for(auto it=history.rbegin();it!=history.rend();it++){
                if(it->type==0){views++; repeats+=distinct.count(it->item);}
                favorites+=it->type==1;
                distinct.insert(it->item);
            }
            float denom=views+1;
            float profile[]={float(views),repeats/denom,favorites/denom,
                             (q.blocked.size()-1)/denom,float(distinct.size())};
            auto& target=streams.at(d);
            int keys[]={q.id,q.anchor.user,q.anchor.item};
            write_value(target,keys);
            write_value(target,profile);
            write_list(target,q.truth);
        }
        return;
    }
    List items;
    for(auto [i,l]:loc){items.push_back(i);stats[i];}
    sort(items.begin(),items.end(),[&](int a,int b){
        return make_pair(-stats[a].popularity,a)<make_pair(-stats[b].popularity,b);
    });
    auto& out=streams.at(d);
    if(method=="tower"){
        // Serialize full segment, including cold items, never a v4 shortlist.
        write_value(out,int(items.size())); write_value(out,int(queries.size()));
        for(int i:items){
            auto& s=stats[i];
            int row[]={i,loc[i],s.views,s.favs,s.msg,s.day,s.last,s.first};
            write_value(out,row);
        }
        for(auto& q:queries){
            auto& h=histories[q.anchor.user];
            int meta[]={q.id,q.anchor.user,q.anchor.item,q.anchor.loc,int(h.size())};
            write_value(out,meta);
            for(auto& e:h){
                int row[]={e.item,e.type,cut-e.time};
                write_value(out,row);
            }
            write_list(out,q.blocked); write_list(out,q.truth);
        }
        return;
    }
    Graph graph;
    ALS als;
    if(method=="graph") graph.fit(events,cut,anchors);
    else als.fit(events,cut,items,stats);
    for(auto& q:queries){
        auto& h=histories[q.anchor.user];
        auto scores=method=="graph"?graph.score(q.anchor,h):als.score(q.anchor,h);
        List result;
        set<int> excluded=q.blocked;
        auto add=[&](int i){
            if(loc.count(i) && excluded.insert(i).second) result.push_back(i);
        };
        size_t n=min(scores.size(),100+excluded.size());
        partial_sort(scores.begin(),scores.begin()+n,scores.end());
        for(size_t j=0;j<n && result.size()<100;j++) add(scores[j].second);
        for(int i:items){if(result.size()==100) break; add(i);}
        int meta[]={q.id,q.anchor.user,q.anchor.item};
        write_value(out,meta);
        write_list(out,q.truth);
        write_value(out,int(result.size()));
        for(int i:result) write_value(out,i);
    }
}

int main(int argc,char** argv){
    assert(argc==3);
    method=argv[1]; worker=stoi(argv[2]);
    assert(method=="graph" || method=="als" || method=="tower" || method=="profiles" || method=="old_profiles");
    vector<int> days{2,3,1,0};
    if(method=="tower") days.push_back(4);
    if(method=="profiles") days={2,3,1};
    if(method=="old_profiles") days={6,5,4};
    for(int d:days) streams[d].open(method+to_string(d)+"_"+to_string(worker)+".bin",ios::binary);
    auto requests=read_file<Event>("q");
    for(auto row:read_file<array<int,2>>("prior")) prior[row[0]].insert(row[1]);
    for(int k=worker;k<64;k+=4){
        map<Key,vector<Item>> catalogs;
        map<Key,vector<Event>> history,requests_by_key;
        for(auto& x:read_file<Item>("catalog"+to_string(k))) catalogs[{x.cat,x.region}].push_back(x);
        for(auto& x:read_file<Event>("history"+to_string(k))) history[{x.cat,x.region}].push_back(x);
        for(auto x:requests) if(((x.cat^x.region)&63)==k) requests_by_key[{x.cat,x.region}].push_back(x);
        for(auto& [key,v]:requests_by_key) history[key];
        for(auto& [key,h]:history){
            stable_sort(h.begin(),h.end(),[](auto a,auto b){return a.time<b.time;});
            for(int d:days) segment(h,catalogs[key],d?vector<Event>{}:requests_by_key[key],d);
        }
        cerr<<method<<" "<<k<<" "<<serial<<endl;
    }
}
