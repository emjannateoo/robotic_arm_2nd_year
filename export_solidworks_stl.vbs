Option Explicit

Const swDocASSEMBLY = 2
Const swSaveAsCurrentVersion = 0
Const swSaveAsOptions_Silent = 1

Dim args, inputPath, outputPath
Dim swApp, model, errors, warnings, ok
Dim fso, outputFolder, outputBase, exportedFile, exportStarted

Set args = WScript.Arguments
If args.Count <> 2 Then
    WScript.Echo "Usage: cscript //nologo export_solidworks_stl.vbs input.SLDASM output.STL"
    WScript.Quit 2
End If

inputPath = args(0)
outputPath = args(1)

On Error Resume Next
Set swApp = CreateObject("SldWorks.Application")
If Err.Number <> 0 Then
    WScript.Echo "Impossible de demarrer SolidWorks: " & Err.Description
    WScript.Quit 3
End If
On Error GoTo 0

swApp.Visible = False
errors = 0
warnings = 0

Set model = swApp.OpenDoc(inputPath, swDocASSEMBLY)

If model Is Nothing Then
    WScript.Echo "Echec d'ouverture. errors=" & errors & " warnings=" & warnings
    swApp.ExitApp
    WScript.Quit 4
End If

model.ForceRebuild3 False
errors = 0
warnings = 0
exportStarted = Now
ok = model.SaveAs3(outputPath, swSaveAsCurrentVersion, swSaveAsOptions_Silent)

swApp.CloseDoc model.GetTitle
swApp.ExitApp

Set fso = CreateObject("Scripting.FileSystemObject")
If Not ok Then
    If fso.FileExists(outputPath) Then
        ok = True
    Else
        outputBase = LCase(fso.GetBaseName(outputPath))
        Set outputFolder = fso.GetFolder(fso.GetParentFolderName(outputPath))
        For Each exportedFile In outputFolder.Files
            If LCase(fso.GetExtensionName(exportedFile.Name)) = "stl" Then
                If Left(LCase(exportedFile.Name), Len(outputBase)) = outputBase Then
                    If exportedFile.DateLastModified >= DateAdd("s", -2, exportStarted) Then
                        ok = True
                        Exit For
                    End If
                End If
            End If
        Next
    End If
End If

If Not ok Then
    WScript.Echo "Echec d'export. errors=" & errors & " warnings=" & warnings
    WScript.Quit 5
End If

WScript.Echo "STL exporte(s) dans: " & fso.GetParentFolderName(outputPath)
WScript.Echo "warnings=" & warnings
