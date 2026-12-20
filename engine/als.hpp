// Implicit ALS for a single category, region and cutoff.
constexpr int D=16;
using Vec=array<float,D>;
using Matrix=vector<Vec>;
using Rows=vector<vector<pair<int,float>>>;
float dot(const Vec& a,const Vec& b){
    float s=0;
    for(int k=0;k<D;k++) s+=a[k]*b[k];
    return s;
}
void axpy(Vec& a,const Vec& b,float w){
    for(int k=0;k<D;k++) a[k]+=w*b[k];
}
Vec unit(Vec a){
    float norm=sqrt(dot(a,a)+1e-12f);
    for(auto& x:a) x/=norm;
    return a;
}
// Solve (Y'CY + lambda I)x = Y'Cp by two warm-started CG steps.
void solve(Matrix& X,const Matrix& Y,const Rows& rows){
    array<Vec,D> gram{};
    for(auto& y:Y) for(int k=0;k<D;k++) axpy(gram[k],y,y[k]);
    for(int k=0;k<D;k++) gram[k][k]+=1.f;
    for(int i=0;i<int(rows.size());i++){
        auto apply=[&](const Vec& v){
            Vec r{};
            for(int k=0;k<D;k++) r[k]=dot(gram[k],v);
            for(auto [j,w]:rows[i]) axpy(r,Y[j],w*dot(Y[j],v));
            return r;
        };
        Vec r=apply(X[i]);
        for(auto& x:r) x=-x;
        for(auto [j,w]:rows[i]) axpy(r,Y[j],1+w);
        Vec p=r;
        float rr=dot(r,r);
        for(int t=0;t<2 && rr>1e-9f;t++){
            Vec z=apply(p);
            float alpha=rr/max(1e-10f,dot(z,p));
            axpy(X[i],p,alpha);
            axpy(r,z,-alpha);
            float next=dot(r,r);
            for(int k=0;k<D;k++) p[k]=r[k]+next/rr*p[k];
            rr=next;
        }
    }
}

class ALS {
    unordered_map<int,int> user_index, item_index;
    List items;
    Matrix U,V;
public:
    void fit(const vector<Event>& events, int cutoff, const List& popular,
             const unordered_map<int,Stats>& stats) {
        for(int i: popular) {
            if(items.size()==12000) break;
            auto& s=stats.at(i);
            if(s.views<2 || s.last>604800) continue;
            item_index[i]=items.size();
            items.push_back(i);
        }
        // Collapse repeated events to a single implicit preference per pair.
        Rows interactions;
        for(auto& e:events) {
            if(e.time>=cutoff) break;
            if(e.time<cutoff-604800 || !item_index.count(e.item)) continue;
            auto [it,added]=user_index.emplace(e.user,user_index.size());
            if(added) interactions.emplace_back();
            float confidence=(e.type==0?1:e.type==1?4:6)*expf((e.time-cutoff)/345600.f);
            interactions[it->second].emplace_back(item_index.at(e.item),confidence);
        }
        Rows inverted(items.size());
        for(int u=0;u<int(interactions.size());++u) {
            auto& row=interactions[u];
            sort(row.begin(),row.end());
            int n=0;
            for(auto [i,w]:row) {
                if(n && row[n-1].first==i) row[n-1].second+=w;
                else row[n++]={i,w};
            }
            row.resize(n);
            for(auto& [i,w]:row) {
                w=12*log1pf(w);
                inverted[i].emplace_back(u,w);
            }
        }
        U.resize(interactions.size()); V.resize(items.size());
        mt19937 rng(42);
        for(auto& v:V) for(float& x:v) x=(int(rng()%2001)-1000)*.0001f;
        for(int step=0;step<4;step++) {
            solve(U,V,interactions);
            solve(V,U,inverted);
        }
    }

    Scores score(const Event& q, const vector<Event>&) const {
        Vec user{},anchor{};
        if(user_index.count(q.user)) user=U[user_index.at(q.user)];
        if(item_index.count(q.item)) anchor=unit(V[item_index.at(q.item)]);
        Scores result;
        for(size_t j=0;j<items.size();j++) {
            float s=dot(user,V[j])+.15f*dot(anchor,unit(V[j]));
            if(s>0) result.emplace_back(-s,items[j]);
        }
        return result;
    }
};
