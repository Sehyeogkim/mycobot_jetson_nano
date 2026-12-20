// Both PS VR2 Sense controllers -> one JSON line per tick (60 Hz) on stdout:
//   {"R":{"x":..,"y":..,"r2":..,"cross":..,"circle":..,"r1":..,"r3":..,"opt":..} | null, "L":{same keys} | null}
// Same fields and conventions as sense-gc.m (copied unchanged from the Air, Butterfingers-Interview/controller),
// which only reads the right controller: x right +, y up + (sign flipped from GameController), r2 = trigger 0..1,
// r1 = grip, r3 = stick click, cross/circle = the two face buttons.
// For the LEFT controller the element names are a GUESS ("Button X"/"Button Y" or "Button A"/"Button B"); keys keep
// the right-hand names so the Python side is the same for both hands. Run with --list to print the real names.
// "opt" = the small options / menu button (wrist toggle in teleop). Its element name is a GUESS too ("Button Options",
// "Button Menu", "Button Home"); if none exists, opt stays false and the rest still works.
//
//   clang -fobjc-arc -framework Foundation -framework GameController sense_pair.m -o sense_pair
//   ./sense_pair --list     # print connected controllers and their button/axis names, then exit
#import <Foundation/Foundation.h>
#import <GameController/GameController.h>

static GCControllerButtonInput* btn(NSDictionary<NSString*,GCControllerButtonInput*> *b, NSArray<NSString*> *names) {
  for (NSString *n in names) if (b[n]) return b[n];
  return nil;
}

static NSString* hand(GCController *c) {
  if (!c) return @"null";
  GCPhysicalInputProfile *p = c.physicalInputProfile;
  NSDictionary<NSString*,GCControllerButtonInput*> *b = p.buttons;
  NSDictionary<NSString*,GCControllerAxisInput*> *a = p.axes;
  GCControllerAxisInput *x = a[@"Thumbstick X Axis"], *y = a[@"Thumbstick Y Axis"];
  GCControllerButtonInput *trig = btn(b, @[@"Trigger"]), *grip = btn(b, @[@"Grip"]),
    *face1 = btn(b, @[@"Button A", @"Button X"]), *face2 = btn(b, @[@"Button B", @"Button Y"]),
    *stick = btn(b, @[@"Thumbstick Button"]),
    *opt = btn(b, @[@"Button Options", @"Button Menu", @"Button Home"]);
  if (!x || !y || !trig || !grip || !face1 || !face2 || !stick) return @"null";
  return [NSString stringWithFormat:@"{\"x\":%.5f,\"y\":%.5f,\"r2\":%.5f,\"cross\":%s,\"circle\":%s,\"r1\":%s,\"r3\":%s,\"opt\":%s}",
          x.value, -y.value, trig.value, face1.pressed ? "true" : "false", face2.pressed ? "true" : "false",
          grip.pressed ? "true" : "false", stick.pressed ? "true" : "false", (opt && opt.pressed) ? "true" : "false"];
}

int main(int argc, const char **argv) { @autoreleasepool {
  setbuf(stdout, NULL);
  BOOL list = argc > 1 && !strcmp(argv[1], "--list");
  GCController.shouldMonitorBackgroundEvents = YES;
  (void)[GCController controllers];
  if (list) {
    [[NSRunLoop currentRunLoop] runUntilDate:[NSDate dateWithTimeIntervalSinceNow:1.5]];
    for (GCController *c in GCController.controllers) {
      printf("%s\n  buttons: %s\n  axes: %s\n", c.vendorName.UTF8String,
             [[c.physicalInputProfile.buttons.allKeys componentsJoinedByString:@", "] UTF8String],
             [[c.physicalInputProfile.axes.allKeys componentsJoinedByString:@", "] UTF8String]);
    }
    if (!GCController.controllers.count) puts("no controllers");
    return 0;
  }
  [NSTimer scheduledTimerWithTimeInterval:1.0 / 60.0 repeats:YES block:^(NSTimer *timer) {
    GCController *r = nil, *l = nil;
    for (GCController *c in GCController.controllers) {
      if ([c.vendorName isEqualToString:@"PlayStation VR2 Sense Controller (R)"]) r = c;
      if ([c.vendorName isEqualToString:@"PlayStation VR2 Sense Controller (L)"]) l = c;
    }
    printf("{\"R\":%s,\"L\":%s}\n", hand(r).UTF8String, hand(l).UTF8String);
  }];
  [[NSRunLoop currentRunLoop] run];
} return 0; }
