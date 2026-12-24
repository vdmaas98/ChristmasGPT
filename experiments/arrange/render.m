// Offline render of note events with the General MIDI sounds that ship with macOS.
#import <AVFoundation/AVFoundation.h>
#import <AudioToolbox/AudioToolbox.h>

static void check(BOOL ok, NSError *error) {
    if (!ok) {
        fprintf(stderr, "%s\n", error.description.UTF8String);
        exit(1);
    }
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        NSError *error = nil;
        NSDictionary *song = [NSJSONSerialization
            JSONObjectWithData:[NSData dataWithContentsOfFile:@(argv[1])] options:0 error:&error];
        check(song != nil, error);
        NSURL *bank = [NSURL fileURLWithPath:@"/System/Library/Components/CoreAudio.component/"
                                              "Contents/Resources/gs_instruments.dls"];
        AVAudioEngine *engine = [AVAudioEngine new];
        AVAudioFormat *format = [[AVAudioFormat alloc] initStandardFormatWithSampleRate:44100
                                                                               channels:2];
        AVAudioUnitReverb *reverb = [AVAudioUnitReverb new];
        [reverb loadFactoryPreset:AVAudioUnitReverbPresetMediumHall];
        reverb.wetDryMix = song[@"wet"] ? [song[@"wet"] floatValue] : 22;
        AVAudioMixerNode *bus = [AVAudioMixerNode new];
        [engine attachNode:reverb];
        [engine attachNode:bus];
        [engine connect:bus to:reverb format:format];
        [engine connect:reverb to:engine.mainMixerNode format:format];
        check([engine enableManualRenderingMode:AVAudioEngineManualRenderingModeOffline
                                         format:format maximumFrameCount:128 error:&error], error);
        NSMutableArray *samplers = [NSMutableArray new];
        for (NSUInteger i = 0; i < [song[@"parts"] count]; i++) {
            AVAudioUnitSampler *sampler = [AVAudioUnitSampler new];
            [engine attachNode:sampler];
            [engine connect:sampler to:bus format:format];
            [samplers addObject:sampler];
        }
        check([engine startAndReturnError:&error], error);
        NSMutableArray *queue = [NSMutableArray new];
        NSUInteger index = 0;
        for (NSDictionary *part in song[@"parts"]) {
            AVAudioUnitSampler *sampler = samplers[index++];
            BOOL drums = [part[@"drums"] boolValue];
            check([sampler loadSoundBankInstrumentAtURL:bank
                                                program:[part[@"program"] unsignedCharValue]
                                                bankMSB:drums ? kAUSampler_DefaultPercussionBankMSB
                                                              : kAUSampler_DefaultMelodicBankMSB
                                                bankLSB:kAUSampler_DefaultBankLSB error:&error], error);
            sampler.volume = [part[@"gain"] floatValue];
            sampler.pan = [part[@"pan"] floatValue];
            for (NSArray *e in part[@"events"]) {
                double start = [e[0] doubleValue];
                [queue addObject:@[ @((long)(start * 44100)), @1, e[1], e[2], sampler ]];
                [queue addObject:@[ @((long)((start + [e[3] doubleValue]) * 44100)), @0, e[1], @0, sampler ]];
            }
        }
        // At equal times release old notes before starting new ones.
        [queue sortUsingComparator:^(NSArray *a, NSArray *b) {
            NSComparisonResult order = [a[0] compare:b[0]];
            return order != NSOrderedSame ? order : [a[1] compare:b[1]];
        }];
        AVAudioFile *file = [[AVAudioFile alloc] initForWriting:[NSURL fileURLWithPath:@(argv[2])]
                                                       settings:format.settings error:&error];
        check(file != nil, error);
        AVAudioPCMBuffer *buffer = [[AVAudioPCMBuffer alloc] initWithPCMFormat:format frameCapacity:128];
        NSUInteger next = 0;
        long total = (long)([song[@"seconds"] doubleValue] * 44100);
        for (long frame = 0; frame < total; frame += 128) {
            while (next < queue.count && [queue[next][0] longValue] < frame + 128) {
                NSArray *e = queue[next++];
                if ([e[1] boolValue]) {
                    [e[4] startNote:[e[2] unsignedCharValue] withVelocity:[e[3] unsignedCharValue] onChannel:0];
                } else {
                    [e[4] stopNote:[e[2] unsignedCharValue] onChannel:0];
                }
            }
            check([engine renderOffline:128 toBuffer:buffer error:&error]
                  == AVAudioEngineManualRenderingStatusSuccess, error);
            check([file writeFromBuffer:buffer error:&error], error);
        }
    }
    return 0;
}
