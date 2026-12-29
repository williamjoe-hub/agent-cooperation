from hall import *
if __name__=='__main__':
    from policy_lib import feature_tensor
    import inspect
    print(inspect.getsource(feature_tensor))
    for n in (FRESH[0],FRESH[-1],MOSAIC[0]):
        print(n)
        with np.load(weights(n),allow_pickle=False)as z:
            for name in z.files:
                x=z[name]
                print(name,x.shape,x.dtype,np.min(x),np.max(x))
    k=kitchen(initial(MAP,10))
    print(MAP)
    print('reachable',sorted(k.floor),'poses',len(k.moves))

