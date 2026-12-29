#include "world.hpp"
void note(int id){
auto g=geo[id].g;
cout<<"f "<<g.a<<" pool ";EVERY(i,g.cellsB)cout<<cells[i]<<' ';cout<<" faces ";EVERY(j,g.facesB)cout<<pose[j]<<' ';cout<<endl;
}
int main(){
init();report();
for(int i=0;i<N;i++){cout<<i<<" cell "<<cells[i]<<" adj ";EVERY(k,conn[i])cout<<cells[k]<<" ";cout<<endl;}
for(int i=0;i<K;i++){cout<<"site "<<i<<" first ";EVERY(k,origin[i])cout<<cells[k]<<" ";cout<<endl;}
int id=freeInitial(2);note(id);
id=geo[expandGeometry(id)].delayed[F+2][2]-1;note(id);
cout<<"NEXT "<<int(geo[expandGeometry(id)].first[F+0].dt)<<endl;
for(int q=1;q<=10;q++)if(geo[id].delayed[F][q]){cout<<q<<" ";note(geo[id].delayed[F][q]-1);}
}
