#import <Foundation/Foundation.h>
#import <GameController/GameController.h>
int main(int argc, const char **argv) { @autoreleasepool{
  setbuf(stdout,NULL);
  BOOL check=argc>1&&!strcmp(argv[1],"--check");
  if (!check) GCController.shouldMonitorBackgroundEvents=YES;
  (void)[GCController controllers];
  __block GCController* right=nil;
  [NSTimer scheduledTimerWithTimeInterval:1.0/60.0 repeats:YES block:^(NSTimer *timer){
    if(!right||![GCController.controllers containsObject:right]){
      if(right){right=nil; puts("null");}
      for(GCController*c in GCController.controllers){
        if([c.vendorName isEqualToString:@"PlayStation VR2 Sense Controller (R)"]){right=c;break;}
      }
    }
    if(!right)return;
    GCPhysicalInputProfile* p=right.physicalInputProfile;
    NSDictionary<NSString*,GCControllerButtonInput*> *b=p.buttons;
    NSDictionary<NSString*,GCControllerAxisInput*> *a=p.axes;
    if(!a[@"Thumbstick X Axis"] || !a[@"Thumbstick Y Axis"] || !b[@"Trigger"] || !b[@"Grip"] || !b[@"Button A"] || !b[@"Button B"] || !b[@"Thumbstick Button"]){fprintf(stderr,"Unexpected profile\n"); exit(2);}
    if(check){puts("Right Sense available. Controller mapping accessible.");exit(0);}
    printf("{\"x\":%.5f,\"y\":%.5f,\"r2\":%.5f,\"cross\":%s,\"circle\":%s,\"r1\":%s,\"r3\":%s}\n",
        a[@"Thumbstick X Axis"].value,-a[@"Thumbstick Y Axis"].value,b[@"Trigger"].value,b[@"Button A"].pressed?"true":"false",b[@"Button B"].pressed?"true":"false",b[@"Grip"].pressed?"true":"false",b[@"Thumbstick Button"].pressed?"true":"false");
  }];
  if(check){[[NSRunLoop currentRunLoop] runUntilDate:[NSDate dateWithTimeIntervalSinceNow:1.5]];puts("Right Sense unavailable");return 1;}
  [[NSRunLoop currentRunLoop] run];
} return 0;}
