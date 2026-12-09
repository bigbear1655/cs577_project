using System.IO;
using System.Linq;
using System.Xml.Linq;
using UnityEditor;
using UnityEditor.Android;
using UnityEditor.Build;
using UnityEditor.Build.Reporting;
using UnityEditor.XR.OpenXR.Features;
using UnityEngine.XR.Management;
using UnityEngine.XR.OpenXR;
using UnityEngine.XR.OpenXR.Features.Interactions;
using Unity.XR.OpenXR.Features.PICOSupport;
using UnityEditor.XR.Management;

public class PicoAndroidBuild : IPostGenerateGradleAndroidProject
{
    public int callbackOrder => 1000;

    public void OnPostGenerateGradleAndroidProject(string path)
    {
        string manifestPath = Path.Combine(path, "src/main/AndroidManifest.xml");
        var manifest = XDocument.Load(manifestPath);
        XName name = XNamespace.Get("http://schemas.android.com/apk/res/android") + "name";
        const string internet = "android.permission.INTERNET";
        if (!manifest.Root.Elements("uses-permission").Any(p => (string)p.Attribute(name) == internet))
        {
            manifest.Root.AddFirst(new XElement("uses-permission", new XAttribute(name, internet)));
            manifest.Save(manifestPath);
        }
    }

    [MenuItem("CS577/Build tracker APK")]
    public static void Build()
    {
        const BuildTargetGroup android = BuildTargetGroup.Android;
        var settings = XRGeneralSettingsPerBuildTarget.XRGeneralSettingsForBuildTarget(android);
        if (settings == null || settings.Manager == null ||
            !settings.Manager.activeLoaders.Any(loader => loader is OpenXRLoader))
            throw new BuildFailedException("Android OpenXR loader is missing.");

        FeatureHelpers.RefreshFeatures(android);
        var xr = OpenXRSettings.GetSettingsForBuildTargetGroup(android);
        if (xr?.GetFeature<PICOFeature>()?.enabled != true ||
            xr.GetFeature<OpenXRExtensions>()?.enabled != true ||
            xr.GetFeature<PICO4UltraControllerProfile>()?.enabled != true)
            throw new BuildFailedException("Enable PICO Support, PICO OpenXR Features and the PICO4 Ultra controller profile.");
        Directory.CreateDirectory("Builds");
        var report = BuildPipeline.BuildPlayer(new BuildPlayerOptions {
            scenes = new[] { "Assets/Tracker.unity" },
            locationPathName = "Builds/CS577Tracker.apk",
            target = BuildTarget.Android,
            options = BuildOptions.None
        });
        if (report.summary.result != BuildResult.Succeeded)
            throw new BuildFailedException($"APK build failed with {report.summary.totalErrors} errors.");
    }
}
