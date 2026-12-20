#include <algorithm>
#include <array>
#include <cassert>
#include <fstream>
#include <map>
#include <set>
#include <vector>
using namespace std;

struct Event { int item, category, region, location, user, time, type; };
using Key = array<int,3>;
Key key(Event e) {return {e.category,e.region,e.user};}

// Same semantics as the validation scan, including stable ordering for ties.
array<float,7> profile(vector<Event>& events, int anchor) {
    set<int> distinct, contacts{anchor}, recent;
    int views=0, repeats=0, favorites=0, session=0, previous=0;
    bool active=true;
    for(auto it=events.rbegin();it!=events.rend();++it) {
        if(previous && previous-it->time>1800) active=false;
        if(active) {
            session++;
            if(recent.size()<6) recent.insert(it->item);
        }
        if(it->type==2) contacts.insert(it->item);
        if(it->type==1) favorites++;
        if(it->type==0) {
            views++;
            repeats+=distinct.count(it->item);
        }
        distinct.insert(it->item);
        previous=it->time;
    }
    const float denom=views+1;
    return {float(session),float(recent.size()),float(views),repeats/denom,
            favorites/denom,(contacts.size()-1)/denom,float(distinct.size())};
}

int main() {
    ifstream input("q.bin",ios::binary);
    assert(input);
    vector<Event> queries;
    map<Key,vector<Event>> history;
    Event e;
    while(input.read((char*)&e,sizeof(e))) {
        queries.push_back(e);
        history[key(e)];
    }
    for(int k=0;k<64;k++) {
        ifstream part("history"+to_string(k)+".bin",ios::binary);
        assert(part);
        vector<Event> buffer(65536);
        while(part) {
            part.read((char*)buffer.data(),buffer.size()*sizeof(Event));
            for(size_t j=0;j<part.gcount()/sizeof(Event);j++){
                auto event=buffer[j];
                auto found=history.find(key(event));
                if(found!=history.end() && event.time<0) found->second.push_back(event);
            }
        }
    }
    for(auto& [k,events]:history)
        stable_sort(events.begin(),events.end(),[](auto a,auto b){return a.time<b.time;});
    ofstream out("profiles.bin",ios::binary);
    for(auto q:queries) {
        auto values=profile(history.at(key(q)),q.item);
        out.write((char*)values.data(),sizeof(values));
    }
    assert(out.good());
}
