class Budget:
    def __init__(self,threshold):
        self.threshold=threshold
        self.steps=[]
        self.drift=0.
    def update(self,i,change):
        self.drift+=change
        left=17-len(self.steps)
        gap=i-self.steps[-1] if self.steps else 0
        if left and (i==0 or gap==5 or 50-i<=2*left or (gap>=2 and 50-i<=5*left and self.drift>=self.threshold)):
            self.steps.append(i)
            self.drift=0.
            return True
        return False
