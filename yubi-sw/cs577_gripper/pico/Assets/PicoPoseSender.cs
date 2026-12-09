using System;
using System.Collections.Generic;
using System.Net.Sockets;
using System.Text;
using UnityEngine;
using UnityEngine.XR;
using UnityEngine.SpatialTracking;
using XRController = UnityEngine.InputSystem.XR.XRController;
using UnityEngine.XR.OpenXR.Features.Interactions;

// Attach to an active object in the Android OpenXR scene. Poses are in tracking space.
public class PicoPoseSender : MonoBehaviour
{
    public string pcAddress = "192.168.1.10";
    public int port = 5577;
    public bool leftController = false;

    [Serializable]
    private class Sample
    {
        public int v = 1;
        public string kind = "pico";
        public string side, origin_id, origin_mode;
        public long seq, source_ns;
        public bool tracked;
        public float[] position = new float[3], rotation = new float[4];
    }

    private readonly Sample sample = new Sample();
    private UdpClient udp;
    private XRInputSubsystem subsystem;
    private readonly List<XRInputSubsystem> systems = new List<XRInputSubsystem>();
    private double nextSocketAttempt;
    private string sendStatus;
    private long sentCount;
    private TextMesh trackingLabel;
    private double nextLabelUpdate;

    private void Start()
    {
        if (!TryGetComponent<Camera>(out var camera))
            return;
        if (!TryGetComponent<TrackedPoseDriver>(out _))
            gameObject.AddComponent<TrackedPoseDriver>();
        var label = new GameObject("Controller status");
        label.transform.SetParent(camera.transform, false);
        label.transform.localPosition = new Vector3(0, 0, 1.5f);
        trackingLabel = label.AddComponent<TextMesh>();
        trackingLabel.anchor = TextAnchor.MiddleCenter;
        trackingLabel.alignment = TextAlignment.Center;
        trackingLabel.fontSize = 48;
        trackingLabel.characterSize = 0.012f;
    }

    private void OnEnable()
    {
        sample.origin_id = Guid.NewGuid().ToString("N");
        sample.side = leftController ? "left" : "right";
        nextSocketAttempt = 0;
        sentCount = 0;
        sendStatus = "Waiting for UDP";
    }

    private void OriginUpdated(XRInputSubsystem source)
    {
        sample.origin_id = Guid.NewGuid().ToString("N");
    }

    private void Update()
    {
        if (subsystem == null || !subsystem.running)
        {
            if (subsystem != null)
                subsystem.trackingOriginUpdated -= OriginUpdated;
            SubsystemManager.GetInstances(systems);
            subsystem = systems.Find(s => s.running);
            if (subsystem != null)
            {
                subsystem.trackingOriginUpdated += OriginUpdated;
                if ((subsystem.GetSupportedTrackingOriginModes() & TrackingOriginModeFlags.Floor) != 0)
                    subsystem.TrySetTrackingOriginMode(TrackingOriginModeFlags.Floor);
                OriginUpdated(subsystem);
            }
        }
        sample.origin_mode = subsystem == null ? "Unknown" : subsystem.GetTrackingOriginMode().ToString();
        sample.source_ns = (long)(Time.realtimeSinceStartupAsDouble * 1e9);
        sample.seq++;
        var hand = leftController ? XRController.leftHand : XRController.rightHand;
        var controller = hand as PICO4UltraControllerProfile.PICO4UltraController;
        var p = controller?.devicePosition.ReadValue() ?? Vector3.zero;
        var q = controller?.deviceRotation.ReadValue() ?? Quaternion.identity;
        var poseFlags = InputTrackingState.Position | InputTrackingState.Rotation;
        sample.tracked = subsystem != null && controller != null && controller.isTracked.isPressed
                         && ((InputTrackingState)controller.trackingState.ReadValue() & poseFlags) == poseFlags;
        sample.position[0] = p.x;
        sample.position[1] = p.y;
        sample.position[2] = p.z;
        sample.rotation[0] = q.x;
        sample.rotation[1] = q.y;
        sample.rotation[2] = q.z;
        sample.rotation[3] = q.w;
        SendSample();
        if (trackingLabel != null && Time.realtimeSinceStartupAsDouble >= nextLabelUpdate)
        {
            string reading = sample.tracked ? p.ToString("F3") + " m" : "Waiting for tracking";
            trackingLabel.text = $"{sample.side} controller\n{reading}\n{pcAddress}:{port}\n{sendStatus} {sentCount}";
            nextLabelUpdate = Time.realtimeSinceStartupAsDouble + 0.2;
        }
    }

    private void SendSample()
    {
        if (Time.realtimeSinceStartupAsDouble < nextSocketAttempt)
            return;
        try
        {
            if (udp == null)
            {
                udp = new UdpClient();
                udp.Connect(pcAddress, port);
            }
            byte[] bytes = Encoding.UTF8.GetBytes(JsonUtility.ToJson(sample));
            udp.Send(bytes, bytes.Length);
            sentCount++;
            sendStatus = "UDP sent";
        }
        catch (SocketException e)
        {
            udp?.Close();
            udp = null;
            sendStatus = "UDP error: " + e.SocketErrorCode;
            Debug.LogWarning(sendStatus);
            nextSocketAttempt = Time.realtimeSinceStartupAsDouble + 2;
        }
    }

    private void OnDisable()
    {
        if (subsystem != null)
            subsystem.trackingOriginUpdated -= OriginUpdated;
        subsystem = null;
        udp?.Close();
        udp = null;
    }
}
