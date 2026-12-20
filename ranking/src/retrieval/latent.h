// Implicit ALS and skip-gram with negative sampling. One model per segment and cutoff.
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

struct Latent {
    unordered_map<int,int> id,uid;
    List items;
    Matrix U,V,E;
    mt19937 rng{42};
    void init(Matrix& a){
        for(auto& v:a) for(auto& x:v) x=(int(rng()%2001)-1000)*.0001f;
    }
    Latent(const vector<Event>& h,int cut,const List& pop,unordered_map<int,Stat>& st){
        for(int i:pop){
            if(items.size()==6000) break;
            if(st[i].v>=3 && st[i].last<=604800){
                id[i]=items.size(); items.push_back(i);
            }
        }
        int n=items.size();
        if(n<2) return;
        vector<vector<array<int,3>>> sessions;
        for(auto& x:h){
            if(x.t>=cut) break;
            if(x.t<cut-604800 || !id.count(x.i)) continue;
            auto [it,added]=uid.emplace(x.u,int(uid.size()));
            if(added) sessions.emplace_back();
            sessions[it->second].push_back({id[x.i],x.t,x.e});
        }
        Rows users(uid.size()),products(n);
        vector<Key> pairs;
        List noise;
        for(int u=0;u<int(sessions.size());u++){
            auto& seq=sessions[u];
            if(seq.size()<2) continue;
            map<int,float> freq;
            for(int j=0;j<int(seq.size());j++){
                auto [a,t,e]=seq[j];
                freq[a]+=e==0?1:e==1?3:6;
                noise.push_back(a);
                for(int k=j-1;k>=0 && k>=j-3 && t-seq[k][1]<=3600;k--){
                    int b=seq[k][0];
                    if(a!=b) pairs.emplace_back(a,b);
                }
            }
            if(freq.size()<2) continue;
            for(auto [i,f]:freq){
                float w=12*log1pf(f);
                users[u].emplace_back(i,w); products[i].emplace_back(u,w);
            }
        }
        U.resize(users.size()); V.resize(n); init(V);
        for(int t=0;t<4;t++){solve(U,V,users); solve(V,U,products);}
        E.resize(n); init(E);
        Matrix context(n);
        // Both directions of a session pair are positive examples.
        auto step=[&](int a,int b,float label){
            float g=.045f*(label-1.f/(1.f+expf(-dot(E[a],context[b]))));
            Vec old=E[a];
            axpy(E[a],context[b],g); axpy(context[b],old,g);
        };
        for(int epoch=0;epoch<3;epoch++){
            shuffle(pairs.begin(),pairs.end(),rng);
            for(auto [a,b]:pairs){
                step(a,b,1); step(b,a,1);
                for(int j=0;j<3;j++){
                    int neg=noise[rng()%noise.size()];
                    if(neg!=b) step(a,neg,0);
                    if(neg!=a) step(b,neg,0);
                }
            }
        }
        for(auto& v:E) v=unit(v);
    }
    pair<List,List> retrieve(Event x,const List& seeds,unordered_map<int,array<float,2>>& sim){
        if(E.empty()) return {};
        Vec query{},user{};
        if(uid.count(x.u)) user=U[uid[x.u]];
        if(id.count(x.i)) axpy(query,E[id[x.i]],2);
        for(int a:seeds) if(id.count(a)) axpy(query,E[id[a]],1);
        query=unit(query);
        vector<pair<float,int>> als,sg;
        for(int j=0;j<int(items.size());j++){
            float a=dot(user,V[j]),b=dot(query,E[j]);
            if(a>0) als.emplace_back(-a,items[j]);
            if(b>0) sg.emplace_back(-b,items[j]);
        }
        auto top=[&](auto& scores,int column){
            List result;
            int k=min(120,int(scores.size()));
            partial_sort(scores.begin(),scores.begin()+k,scores.end());
            for(int j=0;j<k;j++){
                auto [s,i]=scores[j];
                sim[i][column]=-s;
                result.push_back(i);
            }
            return result;
        };
        return {top(als,0),top(sg,1)};
    }
};
