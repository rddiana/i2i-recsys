// Independent co-visitation + P3 alpha graph, with a personal revisit prior.
class Graph {
    unordered_map<int,List> baskets, audience;
    unordered_map<int,unordered_map<int,float>> covisit;
public:
    void fit(const vector<Event>& events, int cutoff, const vector<Event>& queries) {
        unordered_set<int> buyers, seeds;
        for(auto& q:queries) buyers.insert(q.user);
        for(auto& e:events) if(e.time<cutoff && buyers.count(e.user)) seeds.insert(e.item);
        unordered_map<int,deque<Event>> recent;
        for(auto& e:events) {
            if(e.time>=cutoff) break;
            if(e.time<cutoff-604800) continue;
            baskets[e.user].push_back(e.item);
            auto& previous=recent[e.user];
            for(auto& y:previous) {
                if(e.time-y.time>21600) break;
                if(e.item==y.item) continue;
                float weight=expf((y.time-e.time)/7200.f)*(1+e.type);
                if(seeds.count(y.item)) covisit[y.item][e.item]+=weight;
                if(seeds.count(e.item)) covisit[e.item][y.item]+=weight;
            }
            if(!e.type) {
                previous.push_front(e);
                if(previous.size()>8) previous.pop_back();
            }
        }
        for(auto& [u,items]:baskets) {
            sort(items.begin(),items.end());
            items.erase(unique(items.begin(),items.end()),items.end());
            if(items.size()>100) continue;
            for(int i:items) audience[i].push_back(u);
        }
    }

    Scores score(const Event& q,const vector<Event>& history) const {
        List seeds{q.item};
        unordered_set<int> seen{q.item};
        unordered_map<int,float> personal, walk, co;
        int now=history.empty()?q.time:history.back().time;
        for(auto it=history.rbegin();it!=history.rend();++it) {
            int i=it->item;
            if(seeds.size()<10 && seen.insert(i).second) seeds.push_back(i);
            personal[i]+=(it->type==1?6.f:1.f)*expf((it->time-now)/43200.f);
        }
        for(size_t j=0;j<seeds.size();j++){
            int i=seeds[j];
            float weight=1.f/sqrtf(j+1);
            if(covisit.count(i))
                for(auto [k,v]:covisit.at(i)) {
                    size_t degree=audience.count(k)?audience.at(k).size():0;
                    co[k]+=weight*v/sqrtf(5+degree);
                }
            if(!audience.count(i)) continue;
            auto& users=audience.at(i);
            int step=max(1,int(users.size()+399)/400);
            for(size_t t=0;t<users.size();t+=step) {
                if(users[t]==q.user) continue;
                auto& row=baskets.at(users[t]);
                float p=weight*step*powf(float(users.size())*row.size(),-.8f);
                for(int k:row) walk[k]+=p;
            }
        }
        unordered_map<int,float> sum;
        auto fuse=[&](auto& scores,float w){
            Scores v;
            for(auto [i,s]:scores) if(s>0) v.emplace_back(-s,i);
            size_t n=min<size_t>(250,v.size());
            partial_sort(v.begin(),v.begin()+n,v.end());
            for(size_t i=0;i<n;++i) sum[v[i].second]+=w/(10+i);
        };
        fuse(personal,5); fuse(walk,2); fuse(co,1);
        Scores result;
        for(auto [i,s]:sum) result.emplace_back(-s,i);
        return result;
    }
};
