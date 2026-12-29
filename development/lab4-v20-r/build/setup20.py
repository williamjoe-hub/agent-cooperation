from lab20 import *
# Use archived demonstrations as a warm start. Restrict the amount of time the
# models spend exploring counter placements without a productive consumer.
s=(P19/'build/flow19.cpp').read_text()
s=s.replace('bool tidy=false','bool contact=false; bool tidy=false')
s=s.replace('if(kind==0||kind==1)z.s[1]=norm(z.s[1]);','if(kind==1)z.s[1]=norm(z.s[1]);')
s=s.replace('    if(kind==0){','    if(kind==0){',1)
s=s.replace('        for(int j=0;j<6;j++)p[j]=.974f*p[j]/peers+(j<5?.0052f:0);','''        for(int j=0;j<6;j++)p[j]=.974f*p[j]/peers+(j<5?.0052f:0);
        if(contact){
            for(int j=0;j<6;j++)p[j]*=.72f;
            for(style=0;style<3;style++){
                int a=intent(z);
                p[a<0?4:a]+=.28f/3;
            }
        }''')
s=s.replace('if(z.items>=0x1000000u)return -1;', 'if(z.items>=0x1000000u)return -1;')
start=s.index('inline int choices(');end=s.index('void widen(')
s=s[:start]+'''inline int choices(const State&z,int *out){
    int c=0,s=z.s[0],f=mate[s],h=z.h[0];
    const bool active=z.p[0]<=20||(np>1&&z.p[1]<=20);
    const bool need=z.p[0]>20||(np>1&&z.p[1]>20);
    if(h==9&&board[f]==7){out[0]=5;return 1;}
    if(board[f]==2){
        if(h==1&&get(z.items,f)!=1)out[c++]=5;
        if(get(z.items,f)==1&&z.items<256&&
           ((h==3&&(!need||(contact&&useful[f])))|| (h==5&&!active)))out[c++]=5;
    }else if(valid(z,0,f))out[c++]=5;
    for(int a=0;a<4;a++){
        int v=nxt[s][a];if(norm(v)==norm(s))continue;
        int t=mate[v];
        if(v/4!=s/4||valid(z,0,t,true)||(board[t]==2&&((h==1&&get(z.items,t)!=1)||(h==3&&(!need||contact))||(h==5&&!active))))out[c++]=a;
    }
    out[c++]=4;return c;
}
''' + s[end:]
# Width grows from states reached by the policy. Explore all response outcomes
# on its most recent action, even those with low marginal probability.
s=s.replace('if(t.p[b]>(kind==0?.1f:.105f)){','if(t.p[b]>.001f){')
s=s.replace('             State x=t.z;','''             bool cover=t.deployed&&a[j]==t.move;
             if(!cover&&t.p[b]<(kind==0?.085f:.076f))continue;
             State x=t.z;''')
s=s.replace('float d=(a[j]==t.move?.2f:.96f)+.8f*(1-t.p[b])','float d=(cover?.18f:1.f)+.9f*(1-t.p[b])')
s=s.replace('float miss=closed19?(kind==0?1.3f:.36f):(kind==0?.25f:.145f);','float miss=(kind==0?.87f:.50f);')
s=s.replace('if(tidy && u.items>e.z.items)r.constant-=.095f*p;', 'if(u.items>e.z.items)r.constant-=(contact?.035f:.15f)*p;')
s=s.replace('    kind=atoi','    contact=out.find("relay")!=string::npos;kind=atoi')
s=s.replace('if(buf.t%16==0)','if(buf.t%28==0)').replace('*.64','*.48')
s=s.replace('pass<3','pass<4').replace('pass==0?125:pass==1?80:145','pass==0?110:pass==3?125:65').replace('pass==2?3800:1600','pass==3?2600:2300').replace('t<130','t<175')
s=s.replace('if(pass==2)break;', 'if(pass==3)break;').replace('pass==0?(limit19-int(graph.size()))/2:limit19-int(graph.size())','(limit19-int(graph.size()))/(3-pass)')
s=s.replace('e.visits||e.deployed||e.margin>.013f||e.cover>.97f','e.visits||e.deployed||e.margin>.004f||e.cover>.95f')
(D/'future20.cpp').write_bytes(s.encode())
s=(P19/'build/learn19.py').read_text().replace('input19','input20').replace('flow19','future20').replace("D/'corpus'","D/'corpus'")
s=s.replace('if m!=5:folders','if m not in (5,6):folders')
(D/'improve20.py').write_bytes(s.encode())

