using System.Collections;
using System.IO;
using TMPro;
using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.Networking;

// One species as the API describes it. The field names must be exactly the same as in the JSON,
// because JsonUtility fills each field from the JSON key with the same name.
[System.Serializable]
public class SpeciesGuess
{
    public string species;
    public string common_name_es;
    public string common_name_ca;
    public int trees_in_barcelona;
    public float confidence;
}

// The whole answer of POST /process: the best species (the fields inherited from SpeciesGuess),
// plus whether the model is sure and the 3 most likely species.
[System.Serializable]
public class TreeAnswer : SpeciesGuess
{
    public bool sure;
    public SpeciesGuess[] top3;
}

// Press Space (or call Identify from a UI button): Unity captures the square inside the white
// viewfinder, sends it as a JPEG to the API and shows the answer as a 3D label above the tree,
// plus the top 3 on the screen. It follows Dolors' robot example, but it sends a photo
// in a form instead of a JSON.
public class TreeIdentifier : MonoBehaviour
{
    // Same computer as the API, so 127.0.0.1. A phone would need the PC's IP here.
    public string apiUrl = "http://127.0.0.1:5000/process";

    // Side of the viewfinder square, as a share of the screen height. Only what is inside it
    // is sent, so the model does not see the sky or the ground around the photo.
    [Range(0.2f, 1f)] public float viewfinderSize = 0.6f;

    // Save each capture as Captures/last_capture.jpg (next to Assets) to see what the model receives
    public bool saveLastCapture = true;

    [Header("Showing the answer")]
    public TMP_Text labelPrefab;    // 3D TextMeshPro text saved as a prefab: the floating label
    public TMP_Text resultText;     // optional text on a Canvas for the top 3
    public float labelHeight = 2.6f;                                // height of the label above the ground
    public float labelDistance = 6f;                                // with no tree in the centre (webcam): metres in front of the camera
    public Color sureColour = new Color(0.45f, 0.9f, 0.35f);        // green: the model is sure
    public Color notSureColour = new Color(1f, 0.8f, 0.2f);         // yellow: the model is not sure

    private bool busy;        // true while waiting for an answer, so a second press does not send another photo
    private TMP_Text label;   // the label in the scene; it is created once and moved to each tree

    private void Update()
    {
        Keyboard keyboard = Keyboard.current;
        // wasPressedThisFrame is true only in the frame the key goes down, not while it is held
        if (keyboard != null && keyboard.spaceKey.wasPressedThisFrame)
        {
            Identify();
        }
    }

    // Public so that a UI Button can call it from its OnClick list
    public void Identify()
    {
        if (!busy)
        {
            StartCoroutine(CaptureAndSend());
        }
    }

    private IEnumerator CaptureAndSend()
    {
        busy = true;

        // Hide the old label, so it does not appear in the new photo
        if (label != null)
        {
            label.gameObject.SetActive(false);
        }

        // Remember which tree is in the middle of the screen now, before the user walks away
        Transform tree = FindTreeInCentre();

        // The screen can only be captured once the frame has been completely drawn
        yield return new WaitForEndOfFrame();

        // In Play Mode, Vuforia passes the webcam image through a small 640x480 texture and can leave it
        // as the "active" drawing target. null means "the screen", so the capture reads the Game view.
        RenderTexture.active = null;
        Texture2D screenshot = ScreenCapture.CaptureScreenshotAsTexture();
        if (screenshot == null)
        {
            Debug.LogError("Could not capture the screen. Try again.");
            busy = false;   // without this, Identify would stay blocked until Play is stopped
            yield break;
        }

        // Keep only the square inside the viewfinder, in the middle of the screen
        int side = Mathf.RoundToInt(screenshot.height * viewfinderSize);
        int x = (screenshot.width - side) / 2;
        int y = (screenshot.height - side) / 2;
        Texture2D square = new Texture2D(side, side, TextureFormat.RGB24, false);
        square.SetPixels(screenshot.GetPixels(x, y, side, side));
        square.Apply();

        byte[] jpg = square.EncodeToJPG(90);   // quality 90 of 100: small file, almost no loss
        Destroy(screenshot);                   // we only needed the bytes: free the memory
        Destroy(square);

        if (saveLastCapture)
        {
            // Application.dataPath is the Assets folder; ".." goes up to the project folder
            string folder = Path.Combine(Application.dataPath, "..", "Captures");
            Directory.CreateDirectory(folder);
            File.WriteAllBytes(Path.Combine(folder, "last_capture.jpg"), jpg);
        }

        // A form with one file in the field "file", the name the API expects (UploadFile file)
        WWWForm form = new WWWForm();
        form.AddBinaryData("file", jpg, "capture.jpg", "image/jpeg");

        using (UnityWebRequest request = UnityWebRequest.Post(apiUrl, form))
        {
            request.timeout = 30;   // the first prediction can be slow while the model warms up
            Debug.Log("Sending the photo to the API...");

            // Wait for the answer without freezing the scene
            yield return request.SendWebRequest();

            if (request.result != UnityWebRequest.Result.Success)
            {
                // Connection problem (API not running) or an error answer such as 400
                Debug.LogError("The API could not identify the photo."
                               + "\nHTTP code: " + request.responseCode
                               + "\nError: " + request.error
                               + "\nAnswer: " + request.downloadHandler.text);
                busy = false;
                yield break;
            }

            // Turn the JSON text into a TreeAnswer object
            TreeAnswer answer = JsonUtility.FromJson<TreeAnswer>(request.downloadHandler.text);
            if (answer == null || string.IsNullOrEmpty(answer.species))
            {
                Debug.LogError("The answer does not have the expected format: " + request.downloadHandler.text);
                busy = false;
                yield break;
            }

            ShowAnswer(answer, tree);

            // Also write the answer in the Console, useful to check the numbers
            string verdict = answer.sure ? "Sure" : "Not sure";
            Debug.Log(verdict + ": " + answer.species + " (" + answer.common_name_es + " / "
                      + answer.common_name_ca + "), " + Mathf.RoundToInt(answer.confidence * 100) + "%");
            foreach (SpeciesGuess guess in answer.top3)
            {
                Debug.Log("  " + guess.species + ": " + Mathf.RoundToInt(guess.confidence * 100) + "%");
            }
        }

        busy = false;
    }

    // Sends an invisible ray from the middle of the screen and returns the tree it hits, if any
    private Transform FindTreeInCentre()
    {
        Camera cam = Camera.main;
        if (cam == null)
        {
            return null;
        }

        // (0.5, 0.5) is the centre of the screen in viewport coordinates (0 to 1)
        Ray ray = cam.ViewportPointToRay(new Vector3(0.5f, 0.5f, 0f));

        // RaycastAll returns everything the ray goes through within 30 metres, not only the first object.
        // Vuforia adds objects of its own to the scene, and one of them could be in front of the image,
        // so we look for the nearest object that belongs to a tree.
        RaycastHit[] hits = Physics.RaycastAll(ray, 30f);
        System.Array.Sort(hits, (a, b) => a.distance.CompareTo(b.distance));   // nearest first

        foreach (RaycastHit hit in hits)
        {
            Debug.Log("The ray hit " + hit.transform.name + " at " + hit.distance.ToString("0.00") + " m");

            // The ray usually hits the photo panel: climb up its parents until the object tagged Tree
            Transform t = hit.transform;
            while (t != null && !t.CompareTag("Tree"))
            {
                t = t.parent;
            }
            if (t != null)
            {
                return t;
            }
        }

        Debug.Log("The ray did not hit any tree");
        return null;
    }

    // Places the label (on the image's LabelSpot, above the tree or in front of the camera) and fills in the texts
    private void ShowAnswer(TreeAnswer answer, Transform tree)
    {
        if (labelPrefab != null)
        {
            if (label == null)
            {
                label = Instantiate(labelPrefab);   // the first time, make the label from the prefab
            }
            label.gameObject.SetActive(true);
            // Vuforia hides the children of an image when it loses sight of it: make sure the label is visible
            label.GetComponent<Renderer>().enabled = true;

            Camera cam = Camera.main;

            // Does the object in the centre have a child called "LabelSpot"? (the ImageTarget does)
            Transform spot = (tree != null) ? tree.Find("LabelSpot") : null;
            if (spot != null && cam != null)
            {
                // The label becomes a child of the spot, so it moves with the image.
                // false = keep the label's own local values instead of its current place in the world.
                label.transform.SetParent(spot, false);
                label.transform.localPosition = Vector3.zero;

                // Scale it so that it looks as big on screen as a free label at labelDistance metres:
                // twice as far away needs twice the size. (LabelSpot and the ImageTarget keep scale 1.)
                float distance = Vector3.Distance(cam.transform.position, spot.position);
                label.transform.localScale = Vector3.one * (distance / labelDistance);
            }
            else
            {
                // A free label, not attached to anything, at its normal size
                label.transform.SetParent(null, false);
                label.transform.localScale = Vector3.one;

                if (tree != null)
                {
                    // The panel is on the tree's -forward side, facing the walkway:
                    // put the label above it and 1 metre towards the walkway
                    label.transform.position = tree.position + Vector3.up * labelHeight - tree.forward * 1f;
                }
                else if (cam != null)
                {
                    // No tree found (for example a real leaf with the webcam): float in front of the camera.
                    // The label is about 5 metres wide, so further away it looks smaller on screen.
                    label.transform.position = cam.transform.position + cam.transform.forward * labelDistance;
                }
            }

            label.color = answer.sure ? sureColour : notSureColour;
            label.text = answer.sure ? SureText(answer) : NotSureText(answer);
        }

        if (resultText != null)
        {
            resultText.text = Top3Text(answer);
        }
    }

    // Text of the label when the model is sure. <b> (bold) and <i> (italic) are TextMeshPro rich text tags.
    // The black outline that makes it readable against the sky is set in the label's material.
    private static string SureText(TreeAnswer a)
    {
        return "<b>" + a.common_name_es + " · " + a.common_name_ca + "</b>\n"
               + "<i>" + a.species + "</i>\n"
               + Percent(a.confidence) + " · " + a.trees_in_barcelona.ToString("N0") + " trees in Barcelona";
    }

    // Text of the label when the model is not sure: its best guess, with a question mark
    private static string NotSureText(TreeAnswer a)
    {
        return "<b>Not sure</b>\n"
               + "<i>" + a.species + "</i>? " + Percent(a.confidence) + "\n"
               + "Try a closer photo of the leaves";
    }

    // The 3 most likely species, one per line
    private static string Top3Text(TreeAnswer a)
    {
        string text = "<b>Top 3</b>";
        for (int i = 0; i < a.top3.Length; i++)
        {
            SpeciesGuess g = a.top3[i];
            text += "\n" + (i + 1) + ". <i>" + g.species + "</i> (" + g.common_name_es + "): " + Percent(g.confidence);
        }
        return text;
    }

    // 0.973 -> "97%"
    private static string Percent(float confidence)
    {
        return Mathf.RoundToInt(confidence * 100) + "%";
    }

    // Draws the white viewfinder every frame. The lines sit just outside the square,
    // so they are never part of the photo that is sent.
    private void OnGUI()
    {
        float side = Screen.height * viewfinderSize;
        float left = (Screen.width - side) / 2f;
        float top = (Screen.height - side) / 2f;
        float line = 3f;   // line thickness in pixels
        Texture2D white = Texture2D.whiteTexture;

        GUI.DrawTexture(new Rect(left - line, top - line, side + 2 * line, line), white);   // top
        GUI.DrawTexture(new Rect(left - line, top + side, side + 2 * line, line), white);   // bottom
        GUI.DrawTexture(new Rect(left - line, top, line, side), white);                     // left
        GUI.DrawTexture(new Rect(left + side, top, line, side), white);                     // right
    }
}
