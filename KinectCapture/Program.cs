using System;
using System.IO;
using System.IO.Pipes;
using Microsoft.Kinect;

class Program
{
    static void Main()
    {
        KinectSensor sensor = null;
        foreach (var s in KinectSensor.KinectSensors)
        {
            if (s.Status == KinectStatus.Connected)
            {
                sensor = s;
                break;
            }
        }

        if (sensor == null)
        {
            Console.Error.WriteLine("No connected Kinect sensor found.");
            Environment.Exit(1);
            return;
        }

        sensor.ColorStream.Enable(ColorImageFormat.RgbResolution640x480Fps30);
        sensor.Start();

        int frameSize = sensor.ColorStream.FramePixelDataLength; // 640*480*4 bytes (BGRX)
        byte[] buffer = new byte[frameSize];

        Console.WriteLine("Kinect started. Frame size: " + frameSize + " bytes.");
        Console.WriteLine("Waiting for pipe client on \\\\.\\pipe\\kinectcam ...");

        using (var pipe = new NamedPipeServerStream("kinectcam", PipeDirection.Out, 1, PipeTransmissionMode.Byte, PipeOptions.None, 0, frameSize))
        {
            pipe.WaitForConnection();
            Console.WriteLine("Client connected. Streaming frames (Ctrl+C to stop)...");

            while (true)
            {
                using (var frame = sensor.ColorStream.OpenNextFrame(1000))
                {
                    if (frame == null) continue;
                    frame.CopyPixelDataTo(buffer);
                }

                try
                {
                    pipe.Write(buffer, 0, buffer.Length);
                }
                catch (IOException)
                {
                    Console.WriteLine("Client disconnected.");
                    break;
                }
            }
        }

        sensor.Stop();
    }
}
