from pathlib import Path
p=Path('fixed.cpp').read_text()
p=p.replace('int GOAL,HORIZ,mode=0,beam=0;','int GOAL,HORIZ,mode=0,beam=0;int ahead=0,initialChef=1;char firstThing,secondThing;')
p=p.replace('uint8_t a,b,p,q,sc,ori;','uint8_t a,b,p,q,sc,ori,opening=0;')
p=p.replace('return k;\n}','return k|(L(z.opening)<<43);\n}')
p=p.replace('int earliest=dt;',r'''
            if(p&&z.opening){
                if(u!=secondThing)continue;
                dt=max(dt,1+ahead-t);
                if(dt>E||!g.delayed[k][dt])continue;
            }
            int earliest=dt;''')
p=p.replace('if(p)swap(v.a,v.b);','if(p){swap(v.a,v.b);v.opening=0;}')
p=p.replace("if(m==9&&fac[j]!='O')continue;","if(fac[j]!=firstThing)continue;")
p=p.replace('for(int o=1;o<=2;o++){s.ori=o;buckets[1].push_back({s,0,uint8_t(j),-1});}', 's.ori=initialChef;s.opening=1;buckets[1].push_back({s,0,uint8_t(j),-1});')
p=p.replace('report();run();note(HORIZ);','initialChef=atoi(argv[7]);firstThing=argv[8][0];secondThing=argv[8][1];ahead=atoi(argv[9]);report();run();note(HORIZ);')
Path('opening.cpp').write_text(p)
